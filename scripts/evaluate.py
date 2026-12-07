#!/usr/bin/env python
"""Independent deterministic evaluation for CoTV / CoTV+ITS checkpoints.

P0-5: training rollouts must not be used as evaluation. This script:
  * loads a Ray/RLlib PPO checkpoint;
  * runs episodes with ``explore=False`` and fixed seeds;
  * writes SUMO outputs to a dedicated directory (per episode);
  * parses tripinfo/ssm and reports mean/std metrics (delay, travel time,
    fuel, CO2, TTC<3s per vehicle-km, throughput).

Usage:
  USE_ITS=0 python scripts/evaluate.py \
      --checkpoint ~/ray_results/CoTV_1x1grid/<trial>/checkpoint_100 \
      --scenario CoTV_grid --episodes 5 --seed-start 1001

  USE_ITS=1 ITS_CKPT=checkpoints/its_offline/CoTV_1x1grid.pt ITS_H_USED=3 \
  python scripts/evaluate.py --checkpoint ... --scenario CoTV_grid --episodes 5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import sys
import time
from datetime import datetime
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "flow" / "examples", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _reap_sumo_children() -> None:
    """Kill any SUMO child processes owned by this evaluation process."""
    import signal
    me = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            stat = open(f"/proc/{name}/stat", "r").read().split()
            ppid = int(stat[3])
            if ppid != me:
                continue
            cmd = open(
                f"/proc/{name}/cmdline", "rb"
            ).read().replace(b"\0", b" ").decode("utf-8", "ignore")
        except Exception:
            continue
        if "/sumo " in cmd:
            try:
                os.kill(int(name), signal.SIGKILL)
            except Exception:
                pass


def _reap_sumo_for(marker: str) -> None:
    """Kill SUMO processes whose command line contains ``marker``."""
    import signal
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            cmd = open(
                f"/proc/{name}/cmdline", "rb"
            ).read().replace(b"\0", b" ").decode("utf-8", "ignore")
        except Exception:
            continue
        if "/sumo " in cmd and marker in cmd:
            try:
                os.kill(int(name), signal.SIGKILL)
            except Exception:
                pass


def load_flow_params(exp: str):
    """Load ``flow_params`` from a dotted path or a bare config name."""
    if exp.endswith(".py"):
        path = Path(exp) if os.path.isabs(exp) else ROOT / exp
    elif "." in exp:
        path = ROOT / (exp.replace(".", "/") + ".py")
    else:
        matches = glob.glob(str(ROOT / "**" / f"{exp}.py"), recursive=True)
        if not matches:
            raise FileNotFoundError(f"Cannot locate {exp}.py under {ROOT}")
        path = Path(matches[0])
    if not path.exists():
        raise FileNotFoundError(path)
    mod = SourceFileLoader(path.stem, str(path)).load_module()
    fp = getattr(mod, "flow_params", None)
    if fp is None:
        raise RuntimeError(f"'flow_params' not found in {path}")
    return fp


def _new_files(directory: Path, before: set) -> list:
    return [p for p in directory.iterdir() if p.is_file() and p not in before]


def _pick_largest(paths, suffix: str):
    """Pick the largest file with ``suffix``.

    Flow creates several output files per env (wrapper probe reset + seeded
    reset); the seeded episode is the one with the most tripinfo/ssm entries,
    and the empty probe files are tiny.
    """
    candidates = [p for p in paths if p.name.endswith(suffix)]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def _wait_for_xml(path: Path, closing: bytes, timeout: float = 40.0) -> bool:
    """Wait until a SUMO XML file contains its closing root tag.

    Size-stability is not enough: SUMO can pause while writing, and parsing a
    half-written file raises ``no element found``.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            size = path.stat().st_size
            with open(path, "rb") as f:
                f.seek(max(0, size - 4096))
                tail = f.read()
            if closing in tail:
                return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def _tolerant_xml_text(path: Path, root_close: str, last_element_close: str) -> str:
    """Read an XML file that may be missing its closing root tag.

    SUMO keeps the file open while the process is alive, so the final
    ``</tripinfos>`` may not be flushed yet. Every per-vehicle element is
    complete, so truncating after the last element and appending the root close
    is safe for metric extraction.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    if root_close in text:
        return text
    pos = text.rfind(last_element_close)
    if pos != -1:
        text = text[: pos + len(last_element_close)]
    return text + f"\n{root_close}\n"


def parse_tripinfo(path: Path, speed_limit: float = 15.0) -> dict:
    """Parse one SUMO tripinfo file into aggregate metrics (tolerant of an
    unclosed root tag).

    Two delay definitions are reported:
      * ``delay``      = mean SUMO ``timeLoss`` (what we used before);
      * ``delay_paper``= mean(duration - routeLength / speed_limit), which
        matches the CoTV paper's "delay = travel time - ideal travel time".
    """
    import xml.etree.ElementTree as ET

    text = _tolerant_xml_text(path, "</tripinfos>", "</tripinfo>")
    root = ET.fromstring(text)

    rows = []
    for trip in root.iter("tripinfo"):
        duration = float(trip.get("duration", 0.0))
        route_len = float(trip.get("routeLength", 0.0))
        tl = trip.get("timeLoss")
        time_loss = float(tl) if tl is not None else np.nan
        fuel = 0.0
        co2 = 0.0
        em = trip.find("emissions")
        if em is not None:
            try:
                fuel = float(em.get("fuel_abs", 0.0))
                co2 = float(em.get("CO2_abs", 0.0))
            except (TypeError, ValueError):
                pass
        rows.append(
            dict(
                id=trip.get("id"),
                duration=duration,
                routeLength=route_len,
                timeLoss=time_loss,
                waitingTime=float(trip.get("waitingTime", 0.0)),
                departDelay=float(trip.get("departDelay", 0.0)),
                fuel_abs=fuel,
                CO2_abs=co2,
            )
        )

    if not rows:
        return dict(n=0, att=None, delay=None, delay_paper=None,
                    fuel_l100km=None, co2_g_per_km=None, total_length_m=0.0,
                    awt=None, depart_delay=None)

    n = len(rows)
    total_len = sum(r["routeLength"] for r in rows)
    total_duration = sum(r["duration"] for r in rows)
    time_losses = [r["timeLoss"] for r in rows if not np.isnan(r["timeLoss"])]
    delay = float(np.mean(time_losses)) if time_losses else None
    delay_paper = float(np.mean(
        [r["duration"] - r["routeLength"] / max(speed_limit, 1e-6) for r in rows]
    ))
    fuel_sum = sum(r["fuel_abs"] for r in rows)
    co2_sum = sum(r["CO2_abs"] for r in rows)
    return dict(
        n=n,
        att=total_duration / n,
        delay=delay,
        delay_paper=delay_paper,
        fuel_l100km=(fuel_sum / (total_len / 100.0)) if total_len > 0 else None,
        co2_g_per_km=(co2_sum / total_len) if total_len > 0 else None,
        awt=float(np.mean([r["waitingTime"] for r in rows])),
        depart_delay=float(np.mean([r["departDelay"] for r in rows])),
        total_length_m=total_len,
    )


def parse_queue(path: Path) -> dict:
    """Parse SUMO queue-output; returns mean queue length/time over lanes/steps."""
    import re

    text = path.read_text(encoding="utf-8", errors="replace")
    vals, exps, times = [], [], []
    for m in re.finditer(r"<lane\b[^>]*>", text):
        tag = m.group(0)
        q = re.search(r'queueing_length="([^"]+)"', tag)
        qe = re.search(r'queueing_length_experimental="([^"]+)"', tag)
        qt = re.search(r'queueing_time="([^"]+)"', tag)
        try:
            if q:
                vals.append(float(q.group(1)))
            if qe:
                exps.append(float(qe.group(1)))
            if qt:
                times.append(float(qt.group(1)))
        except ValueError:
            pass
    return dict(
        aql_m=float(np.mean(vals)) if vals else None,
        aql_m_exp=float(np.mean(exps)) if exps else None,
        queue_time_mean=float(np.mean(times)) if times else None,
    )


def count_ttc_conflicts(path: Path, threshold: float = 3.0) -> int:
    """Count TTC observations <= threshold in a SUMO SSM file.

    Regex-based on purpose: the SSM file may be missing its closing root tag
    while SUMO is still running, and we only need the TTCSpan values.
    """
    import re

    text = path.read_text(encoding="utf-8", errors="replace")
    count = 0
    for match in re.finditer(r'TTCSpan\s+values="([^"]*)"', text):
        for x in match.group(1).split():
            if x == "NA":
                continue
            try:
                if float(x) <= threshold:
                    count += 1
            except ValueError:
                continue
    return count


def _strip_action(out):
    return out[0] if isinstance(out, tuple) else out


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic CoTV evaluation.")
    parser.add_argument("--checkpoint", default=None,
                        help="Ray checkpoint directory (required for --policy checkpoint)")
    parser.add_argument("--policy", choices=["checkpoint", "fixedtime", "fixedtime_cav"],
                        default="checkpoint",
                        help="checkpoint policy or fixed-time baseline")
    parser.add_argument("--cycle-seconds", type=float, default=60.0,
                        help="fixed-time cycle length in seconds (half per phase)")
    parser.add_argument("--scenario", required=True, help="exp config name or dotted path")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--output-dir", default=None,
                        help="default: eval_output/<scenario>_<timestamp>")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="safety guard; default horizon+5")
    parser.add_argument("--no-ttc", action="store_true", help="skip SSM parsing")
    args = parser.parse_args()

    checkpoint = None
    if args.policy in ("checkpoint", "fixedtime_cav"):
        if not args.checkpoint:
            print("[ERROR] --checkpoint is required for --policy checkpoint")
            return 2
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        if not checkpoint.exists():
            print(f"[ERROR] checkpoint not found: {checkpoint}")
            return 2

    flow_params = load_flow_params(args.scenario)
    scenario = flow_params.get("exp_tag", Path(args.scenario).stem)
    horizon = int(flow_params["env"].horizon)
    speed_limit = float(
        flow_params["env"].additional_params.get("target_velocity", 15.0)
    )

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else (
        ROOT / "eval_output" / f"{scenario}_{ts}"
    )
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Each episode gets its own SUMO output directory. The env is closed after
    # the episode, which guarantees tripinfo/ssm files are complete before we
    # parse them (SUMO writes them incrementally and closes the XML at exit).
    sim = flow_params.get("sim") or flow_params.get("sim_params")
    sim.render = False
    # One fresh env per episode: restart_instance=True makes Flow start a
    # second SUMO in reset() without closing the constructor's instance, which
    # both leaks processes and replaces our fixed seed with a random one.
    sim.restart_instance = False

    # Evaluation must never update the predictor.
    os.environ["ITS_TRAIN_PRED"] = "0"

    from flow.utils.registry import make_create_env
    from flow.envs.multiagent.its_two_branch_model import register_its_two_branch_model

    register_its_two_branch_model()
    create_env, gym_name = make_create_env(params=flow_params, version=0)

    use_its = os.getenv("USE_ITS", "0") == "1"
    use_pfcc = os.getenv("PFCC", "0") == "1"
    if use_pfcc and use_its:
        raise RuntimeError("PFCC=1 and USE_ITS=1 are mutually exclusive")
    print(f"[eval] USE_ITS={int(use_its)}, PFCC={int(use_pfcc)}, "
          f"H_USED={os.getenv('ITS_H_USED', '3')}")

    def make_eval_env(seed: int):
        ep_dir = out_dir / f"seed_{seed}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        sim.emission_path = str(ep_dir)
        sim.restart_instance = False
        sim.seed = int(seed)
        os.environ["SUMO_SEED"] = str(int(seed))
        base = create_env()
        if use_pfcc:
            from cotvts.control.pfcc_wrapper import PFCCWrapper
            ckpt = os.getenv("PFCC_CKPT", "").strip()
            if not ckpt:
                raise ValueError("PFCC=1 requires PFCC_CKPT")
            env = PFCCWrapper(
                base,
                ckpt_path=ckpt,
                lookahead=os.getenv("PFCC_LOOKAHEAD", "1") == "1",
                pbrs=os.getenv("PFCC_PBRS", "0") == "1",
                gamma=float(os.getenv("PFCC_GAMMA", "0.999")),
                risk_lambda=float(os.getenv("PFCC_RISK_LAMBDA", "0.5")),
                history_len=int(os.getenv("PFCC_HISTORY", "24")),
                frame_skip=int(os.getenv("PFCC_FRAME_SKIP", "2")),
                min_green_steps=int(os.getenv("PFCC_MIN_GREEN", "10")),
                phi_scale=float(os.getenv("PFCC_PHI_SCALE", "1.0")),
            )
        elif use_its:
            from flow.envs.multiagent.iTransformer import ITSPredictorWrapper
            env = ITSPredictorWrapper(
                base,
                ckpt_path=None,  # reads ITS_CKPT
                h_used=int(os.getenv("ITS_H_USED", "3")),
                worker_idx=0,
            )
        else:
            env = base
        return env, ep_dir

    # Load policies directly from the checkpoint. This avoids creating RLlib
    # rollout workers (and therefore avoids re-registering the env in 15
    # separate processes). `Policy.from_checkpoint` restores the exact policy
    # objects, including observation/action spaces and custom models.
    policy_tl = None
    policy_cav = None

    if args.policy in ("checkpoint", "fixedtime_cav"):
        from ray.rllib.policy.policy import Policy

        try:
            from flow.envs.multiagent.its_two_branch_model import (
                register_its_two_branch_model,
            )
            register_its_two_branch_model()
        except Exception:
            pass

        try:
            policies = Policy.from_checkpoint(
                str(checkpoint), policy_ids=["tl", "cav"]
            )
        except Exception:
            policies = Policy.from_checkpoint(str(checkpoint))
        if not isinstance(policies, dict):
            policies = {"default_policy": policies}

        policy_ids = list(policies.keys())
        print(f"[eval] checkpoint policies: {policy_ids}")

        def _pick_policy(*names):
            for n in names:
                if n in policies:
                    return policies[n]
            return next(iter(policies.values()))

        policy_tl = _pick_policy("tl", "default_policy")
        policy_cav = _pick_policy("cav", "default_policy")
    else:
        print(f"[eval] fixed-time baseline: cycle={args.cycle_seconds}s")

    per_episode = []
    max_steps = args.max_steps or (horizon + 5)

    for ep in range(args.episodes):
        seed = args.seed_start + ep
        env, ep_dir = make_eval_env(seed)
        # Wrapper construction performs a probe reset; snapshot its files so we
        # only parse the seeded episode below.
        before = set(p for p in ep_dir.iterdir() if p.is_file())
        rec = dict(seed=seed, steps=0, tripinfo=None, ssm=None)

        try:
            ret = env.reset(seed=seed)
            obs = ret[0] if isinstance(ret, tuple) else ret

            if ep == 0 and args.policy in ("checkpoint", "fixedtime_cav"):
                try:
                    env_obs = (
                        env.observation_space.shape[0]
                        if use_its
                        else env.observation_space_tl.shape[0]
                    )
                    pol_obs = policy_tl.observation_space.shape[0]
                    print(f"[eval] TL obs: env={env_obs}, policy={pol_obs}")
                    if int(pol_obs) != int(env_obs):
                        print("[eval][WARN] obs mismatch: check USE_ITS / ITS_H_USED / ITS_C_PER_AGENT")
                except Exception:
                    pass

            tl_ids = set()
            try:
                tl_ids = set(str(t) for t in env.k.traffic_light.get_ids())
            except Exception:
                tl_ids = set(k for k in obs if "center" in str(k))

            tl_timer = {aid: 0 for aid in tl_ids}
            half_cycle = max(1, int(args.cycle_seconds / 2.0))

            steps = 0
            done_all = False
            while not done_all and steps < max_steps:
                steps += 1
                actions = {}
                if args.policy in ("fixedtime", "fixedtime_cav"):
                    for aid in obs:
                        if aid == "__all__":
                            continue
                        if aid in tl_ids:
                            switch = 1 if tl_timer.get(aid, 0) >= half_cycle else 0
                            tl_timer[aid] = 0 if switch else tl_timer.get(aid, 0) + 1
                            actions[aid] = switch
                        else:
                            if args.policy == "fixedtime_cav":
                                actions[aid] = _strip_action(
                                    policy_cav.compute_single_action(
                                        np.asarray(obs[aid], dtype=np.float32),
                                        explore=False,
                                    )
                                )
                            else:
                                actions[aid] = np.zeros(1, dtype=np.float32)
                else:
                    for aid, ob in obs.items():
                        if aid == "__all__":
                            continue
                        policy = policy_tl if aid in tl_ids else policy_cav
                        actions[aid] = _strip_action(
                            policy.compute_single_action(
                                np.asarray(ob, dtype=np.float32), explore=False
                            )
                        )

                ret = env.step(actions)
                if len(ret) == 4:
                    obs, _, dones, _ = ret
                    done_all = bool(dones.get("__all__", False)) or (
                        bool(dones) and all(bool(v) for v in dones.values())
                    )
                else:
                    obs, _, terminated, truncated, _ = ret
                    done_all = bool(
                        terminated.get("__all__", False)
                        or truncated.get("__all__", False)
                    )
            rec["steps"] = steps
        finally:
            env.close()
            # Flow's close() does not always reap the SUMO child; force-kill
            # the per-episode process so 20 episodes do not leave 20 servers.
            try:
                base = getattr(env, "env", env)
                base.k.simulation.sumo_proc.kill()
            except Exception:
                pass
            _reap_sumo_for(str(ep_dir))
            _reap_sumo_children()

        # Files are complete after env.close(); prefer files created by the
        # seeded episode (exclude the wrapper's probe reset). If no new
        # tripinfo appears (fixed-time env writes at creation), fall back to
        # the largest file in the episode dir.
        deadline = time.time() + 5.0
        new_files = []
        while time.time() < deadline:
            new_files = [
                p for p in ep_dir.iterdir() if p.is_file() and p not in before
            ]
            if any(p.name.endswith("-tripinfo.xml") for p in new_files):
                break
            time.sleep(0.2)

        if any(p.name.endswith("-tripinfo.xml") for p in new_files):
            files = new_files
        else:
            files = [p for p in ep_dir.iterdir() if p.is_file()]
        trip_path = _pick_largest(files, "-tripinfo.xml")
        ssm_path = _pick_largest(files, "-ssm.xml")
        queue_path = _pick_largest(files, "-queue.xml")

        if trip_path is not None:
            stable = out_dir / f"seed_{seed}_tripinfo.xml"
            stable.write_bytes(trip_path.read_bytes())
            rec["tripinfo"] = str(stable)
            try:
                rec.update(parse_tripinfo(stable, speed_limit=speed_limit))
            except Exception as exc:
                print(f"[eval][WARN] tripinfo parse failed: {exc}")
        if queue_path is not None:
            stable_q = out_dir / f"seed_{seed}_queue.xml"
            stable_q.write_bytes(queue_path.read_bytes())
            rec["queue"] = str(stable_q)
            try:
                rec.update(parse_queue(stable_q))
            except Exception as exc:
                print(f"[eval][WARN] queue parse failed: {exc}")
        if rec.get("n") is not None:
            rec["throughput_veh_h"] = float(rec["n"]) / max(horizon / 3600.0, 1e-9)
        if ssm_path is not None and not args.no_ttc:
            stable = out_dir / f"seed_{seed}_ssm.xml"
            stable.write_bytes(ssm_path.read_bytes())
            rec["ssm"] = str(stable)
            try:
                rec["ttc_lt3"] = count_ttc_conflicts(stable, threshold=3.0)
            except Exception as exc:
                print(f"[eval][WARN] ssm parse failed: {exc}")
                rec["ttc_lt3"] = None
            total_km = (rec.get("total_length_m") or 0.0) / 1000.0
            rec["ttc_lt3_per_veh_km"] = (
                rec["ttc_lt3"] / total_km
                if rec.get("ttc_lt3") is not None and total_km > 0
                else None
            )
        per_episode.append(rec)
        print(
            f"[eval] episode {ep + 1}/{args.episodes} seed={seed} "
            f"steps={steps} n={rec.get('n')} "
            f"delay={rec.get('delay')} att={rec.get('att')} "
            f"ttc_lt3={rec.get('ttc_lt3')}"
        )

    keys = ["att", "delay", "delay_paper", "fuel_l100km", "co2_g_per_km",
            "awt", "depart_delay", "aql_m", "aql_m_exp", "queue_time_mean",
            "throughput_veh_h", "ttc_lt3", "ttc_lt3_per_veh_km", "n"]
    aggregate = {}
    for k in keys:
        vals = [r.get(k) for r in per_episode if r.get(k) is not None]
        if vals:
            aggregate[k] = dict(
                mean=float(np.mean(vals)),
                std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                n=len(vals),
            )

    summary = dict(
        checkpoint=str(checkpoint) if checkpoint is not None else None,
        policy=args.policy,
        cycle_seconds=args.cycle_seconds if args.policy in ("fixedtime", "fixedtime_cav") else None,
        scenario=scenario,
        use_its=use_its,
        its_ckpt=os.getenv("ITS_CKPT", ""),
        its_h_used=os.getenv("ITS_H_USED", ""),
        episodes=args.episodes,
        seed_start=args.seed_start,
        output_dir=str(out_dir),
        per_episode=per_episode,
        aggregate=aggregate,
        timestamp=ts,
    )
    # Reap any SUMO child processes orphaned by Flow's reset/close path.
    try:
        marker = str(out_dir)
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                cmd = open(
                    f"/proc/{name}/cmdline", "rb"
                ).read().replace(b"\0", b" ").decode("utf-8", "ignore")
            except Exception:
                continue
            if "/sumo " in cmd and marker in cmd:
                try:
                    os.kill(int(name), signal.SIGKILL)
                except Exception:
                    pass
    except Exception:
        pass

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Deterministic evaluation (explore=False) ===")
    for k, v in aggregate.items():
        print(f"{k:20s}: {v['mean']:.6f} ± {v['std']:.6f} (n={v['n']})")
    print(f"\nsummary -> {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
