#!/usr/bin/env python
"""Collect paired counterfactual forecasting windows (SUMO state branching).

For each episode we drive the CoTV policy to an anchor state, save the SUMO
state, and roll the *same* state forward twice: TL hold vs TL switch at the
first future frame (then hold).  Branch features are read with direct TraCI
queries because Flow's kernel caches are stale after ``loadState``.

SUMO 1.10's state writer omits the mandatory ``done`` attribute on
``<flowState>``; we patch it before loading, and send ``CMD_LOAD_SIMSTATE``
(0x96) manually because the traci package bundled in the conda env predates
``loadState``.  Both branches load the identical patched state, so the
comparison is valid.

Example:
  python scripts/collect_counterfactual.py \
    --checkpoint artifacts/runs/<E00 run>/checkpoint \
    --scenario CoTV_grid --episodes 60 --L 24 --H 6 --skip 2 \
    --seed 42 --out data/processed/CoTV_1x1grid_cf_train_s42.npz
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import tempfile
from collections import deque
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
import traci.constants as tc

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT, ROOT / "flow", ROOT / "flow" / "examples"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cotvts.control.features import build_tl_out_edge_map  # noqa: E402

CMD_LOAD_SIMSTATE = 0x96


def _strip(out):
    return out[0] if isinstance(out, tuple) else out


def _policy_actions(obs, tl_set, policy_tl, policy_cav):
    actions = {}
    for aid, ob in obs.items():
        if aid == "__all__":
            continue
        pol = policy_tl if aid in tl_set else policy_cav
        actions[aid] = _strip(pol.compute_single_action(
            np.asarray(ob, dtype=np.float32), explore=False
        ))
    return actions


def _raw_features(api, env, tl_ids, edge_map, n_edges, c_pa, num_observed):
    edge_len = {e: float(env.k.network.edge_length(e))
                for e in env.k.network.get_edge_list()}
    by_edge = {e: [] for e in edge_len}
    for vid in api.vehicle.getIDList():
        road = api.vehicle.getRoadID(vid)
        if road in by_edge:
            by_edge[road].append(vid)
    out = []
    edge_feats = 4 * n_edges
    for aid in tl_ids:
        block = []
        for edge in edge_map[aid][:n_edges]:
            vehs = by_edge.get(edge, [])
            pos = [api.vehicle.getLanePosition(v) for v in vehs]
            spd = [api.vehicle.getSpeed(v) for v in vehs]
            order = sorted(range(len(vehs)), key=lambda i: pos[i],
                           reverse=True)[:num_observed]
            speed = float(np.mean([spd[i] for i in order])) if order else 0.0
            length = edge_len.get(edge, 0.0)
            dists = [length - pos[i] for i in order]
            queue = float(sum(1 for d in dists if d < 10.0))
            dist_mean = float(np.mean(dists)) if dists else length
            block += [float(len(vehs)), speed, queue, dist_mean]
        # Dublin TLs have variable incoming-edge counts; zero-pad each TL
        # block to the fixed collector layout so C == c_pa * n_tl.
        while len(block) < edge_feats:
            block += [0.0, 0.0, 0.0, 0.0]
        state = api.trafficlight.getRedYellowGreenState(aid).lower()
        yellow = 1.0 if "y" in state else 0.0
        direction = 0.0 if state[0] in ("g", "y") else 1.0
        block = block[:edge_feats]
        block.append((direction + 0.5 * yellow) / 1.5)
        out += block
    # ``c_pa`` is per-agent; the concatenated vector covers every TL.
    return np.asarray(out, dtype=np.float32)[:c_pa * len(tl_ids)]


def _pressure_from_api(api, tl_ids, edge_map, out_map, w_max):
    """CoTV pressure (out_count - in_count) / w_max for every TL."""
    counts = {}
    for vid in api.vehicle.getIDList():
        road = api.vehicle.getRoadID(vid)
        counts[road] = counts.get(road, 0) + 1
    out = []
    for aid in tl_ids:
        inc = sum(counts.get(e, 0) for e in edge_map.get(aid, []))
        outs = sum(counts.get(e, 0) for e in out_map.get(aid, []))
        out.append((outs - inc) / float(w_max))
    return np.asarray(out, dtype=np.float32)


def _is_green(env, api, tl_ids, i) -> bool:
    node = str(tl_ids[i])
    if hasattr(env, "currently_yellow"):
        if int(np.ravel(env.currently_yellow)[i]) == 1:
            return False
    else:
        if int(np.ravel(env.currently_yellows)[i]) == 1:
            return False
    state = str(api.trafficlight.getRedYellowGreenState(node)).lower()
    return ("g" in state) and ("y" not in state)


def _apply_tl(env, api, tl_ids, i, action):
    """Replicate CoTV's _apply_rl_actions signal logic via direct TraCI.

    ``tl_ids`` carries the real TraCI node id (center0 for grids, numeric
    junction ids for Dublin).  Grid envs keep ``direction`` /
    ``currently_yellow``; the SumoNetwork CoTV env keeps ``states_tl`` /
    ``currently_yellows``.  Both state machines are mirrored exactly.
    """
    node = str(tl_ids[i])
    if hasattr(env, "currently_yellow"):
        if int(env.currently_yellow[i]) == 1:
            env.last_change[i] += env.sim_step
            if env.last_change[i] >= env.min_switch_time:
                state = "GrGr" if int(env.direction[i]) == 0 else "rGrG"
                api.trafficlight.setRedYellowGreenState(node, state)
                env.currently_yellow[i] = 0
        elif action > 0:
            state = "yryr" if int(env.direction[i]) == 0 else "ryry"
            api.trafficlight.setRedYellowGreenState(node, state)
            env.last_change[i] = 0.0
            env.direction[i] = not env.direction[i]
            env.currently_yellow[i] = 1
        return

    states = env.states_tl[node]
    now = api.trafficlight.getRedYellowGreenState(node)

    def _advance():
        idx = states.index(now)
        nxt = states[0] if now == states[-1] else states[idx + 1]
        api.trafficlight.setRedYellowGreenState(node, nxt)
        if "G" not in nxt:
            env.currently_yellows[i] = 1
            env.last_changes[i] = 0.0
        else:
            env.currently_yellows[i] = 0

    if int(env.currently_yellows[i]) == 1:
        env.last_changes[i] += env.sim_step
        if round(float(env.last_changes[i]), 8) >= env.min_switch_time:
            _advance()
    elif action > 0:
        _advance()


def _save_and_patch(api, path):
    api.simulation.saveState(path)
    text = Path(path).read_text(encoding="utf-8")
    patched = re.sub(
        r"<flowState([^>]*?)/>",
        lambda m: "<flowState" + m.group(1) + ' done="0"/>',
        text,
    )
    Path(path).write_text(patched, encoding="utf-8")


def _load(api, path):
    # ``api`` is the TraCI Connection.  Depending on sys.path it can be the
    # SUMO-tools build (has _sendCmd) or the older conda build (has
    # _beginMessage/_packString/_sendExact); support both.
    if hasattr(api, "_sendCmd"):
        api._sendCmd(tc.CMD_SET_SIM_VARIABLE, CMD_LOAD_SIMSTATE, "", "s", path)
    else:
        api._beginMessage(tc.CMD_SET_SIM_VARIABLE, CMD_LOAD_SIMSTATE, "",
                          1 + 4 + len(path))
        api._packString(path)
        api._sendExact()


def _shutdown_env(env) -> None:
    """Close the kernel and kill the full SUMO process group.

    Flow's ``env.close()`` only closes the TraCI socket; the SUMO wrapper and
    its child can stay alive.  ``teardown_sumo`` uses killpg, and the explicit
    killpg fallback covers the case where ``close`` already raised.
    """
    try:
        env.close()
    except Exception:
        pass
    try:
        env.k.simulation.teardown_sumo()
    except Exception:
        pass
    try:
        proc = env.k.simulation.sumo_proc
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        pass


def _snapshot(env):
    return {
        n: np.array(getattr(env, n), copy=True)
        for n in ("direction", "currently_yellow", "last_change",
                  "time_counter", "currently_yellows", "last_changes")
        if hasattr(env, n)
    }


def _restore(env, snap):
    for n, v in snap.items():
        setattr(env, n, np.array(v, copy=True))


def _branch(api, env, tl_ids, edge_map, out_map, w_max, n_edges, c_pa,
            num_observed, tl_index, action, horizon, skip, path, snap):
    _load(api, path)
    _restore(env, snap)
    frames = []
    pressures = []
    for f in range(horizon):
        for sub in range(skip):
            for i in range(len(tl_ids)):
                _apply_tl(env, api, tl_ids, i,
                          action if (f == 0 and sub == 0 and i == tl_index)
                          else 0)
            api.simulationStep()
        frames.append(_raw_features(
            api, env, tl_ids, edge_map, n_edges, c_pa, num_observed
        ))
        pressures.append(_pressure_from_api(
            api, tl_ids, edge_map, out_map, w_max
        ))
    return np.stack(frames, axis=0), np.stack(pressures, axis=0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None,
                   help="CoTV policy checkpoint; random actions if omitted")
    p.add_argument("--scenario", default="CoTV_grid")
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--L", type=int, default=24)
    p.add_argument("--H", type=int, default=6)
    p.add_argument("--skip", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-observed", type=int, default=0,
                   help="vehicles per edge used for features (0 = env default)")
    p.add_argument("--num-local-edges", type=int, default=0,
                   help="edges per TL override (0 = env/max)")
    p.add_argument("--tl-mode", choices=["random", "all"], default="random",
                   help="random: one TL pair per episode (1x1 protocol); "
                        "all: hold/switch pair for every TL at the anchor "
                        "(needed for 1x6/Dublin coverage)")
    p.add_argument("--max-tl-per-anchor", type=int, default=0,
                   help="with --tl-mode all, cap sampled green TLs per anchor "
                        "(0 = all); lower values reduce loadState pressure")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    mod = SourceFileLoader(
        "its_offline_predictor",
        str(ROOT / "evaluation" / "its_offline_predictor.py"),
    ).load_module()
    from flow.utils.registry import make_create_env

    flow_params = mod._load_flow_params_from_any(args.scenario)
    sim = flow_params.get("sim") or flow_params.get("sim_params")
    sim.restart_instance = False
    sim.render = False
    create_env, _ = make_create_env(params=flow_params, version=0)
    rng = np.random.default_rng(args.seed)

    policy_tl = policy_cav = None
    if args.checkpoint:
        from ray.rllib.policy.policy import Policy
        policies = Policy.from_checkpoint(
            str(Path(args.checkpoint).expanduser().resolve()),
            policy_ids=["tl", "cav"],
        )
        policy_tl, policy_cav = policies["tl"], policies["cav"]

    state_path = str(Path(tempfile.gettempdir()) / "cotvts_cf_state.xml")
    Xs, Ys, As, pair_ids, branches, ep_ids = [], [], [], [], [], []
    Ps, P0s = [], []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(".partial.npz")
    c_pa = 0
    n_actions = 0
    n_edges = 0
    num_observed = 1
    tl_ids: list[str] = []

    def _save(path: Path) -> None:
        """Persist whatever has been collected so far (crash-safe)."""
        if not Xs:
            return
        X_arr = np.stack(Xs, axis=0)
        payload = dict(
            X=X_arr, Y=np.stack(Ys, axis=0),
            A=np.stack(As, axis=0),
            pair_id=np.asarray(pair_ids, dtype=np.int64),
            branch=np.asarray(branches, dtype=np.int8),
            episode_ids=np.asarray(ep_ids, dtype=np.int32),
            L=args.L, H=args.H, C=X_arr.shape[-1], C_per_agent=c_pa,
            frame_interval=args.skip, seed=args.seed,
            action_dim=n_actions,
            # P0-2 feature contract: the runtime wrapper asserts these
            # before using the predictor for control.
            num_local_edges=n_edges,
            num_observed=num_observed,
            phase=1,
            feature_version="v2",
            tl_ids=",".join(str(t) for t in tl_ids),
        )
        if Ps:
            payload["P"] = np.stack(Ps, axis=0)
            payload["P0"] = np.stack(P0s, axis=0)
        np.savez_compressed(path, **payload)

    reporter = None
    try:
        from cotvts.utils.progress import ProgressReporter
        cf_name = Path(args.out).stem
        reporter = ProgressReporter(
            name=f"cf:{cf_name}", total=args.episodes, unit="episode",
            kind="cf", key=cf_name,
        )
    except Exception:
        reporter = None

    for ep in range(args.episodes):
        # Fresh env per episode: loadState invalidates Flow's kernel
        # subscriptions, so reusing the env across episodes is unsafe.
        sim.seed = int(args.seed) + ep
        os.environ["SUMO_SEED"] = str(int(args.seed) + ep)
        env = create_env()
        ret = env.reset()
        obs = ret[0] if isinstance(ret, tuple) else ret
        tl_ids = [str(t) for t in mod._resolve_tl_ids(env, obs)]
        tl_set = set(tl_ids)
        edge_map = mod._build_tl_edge_map(env, tl_ids)
        out_map = build_tl_out_edge_map(env, tl_ids, edge_map)
        if not out_map and hasattr(env, "mapping_out"):
            out_map = {str(k): list(v) for k, v in env.mapping_out.items()}
        edge_lengths = []
        for edges in list(edge_map.values()) + list(out_map.values()):
            for e in edges:
                try:
                    edge_lengths.append(float(env.k.network.edge_length(e)))
                except Exception:
                    pass
        w_max = max(1.0, (max(edge_lengths) if edge_lengths else 7.5) / 7.5)
        n_edges = int(
            args.num_local_edges
            or getattr(env, "num_local_edges", 0)
            or max(len(v) for v in edge_map.values())
        )
        c_pa = 4 * n_edges + 1
        n_actions = len(tl_ids) + 1
        num_observed = int(
            args.num_observed or getattr(env, "num_observed", 1)
        )
        horizon = int(getattr(env.env_params, "horizon", 720))
        max_frames = horizon // max(1, args.skip) + 2
        api = env.k.simulation.kernel_api

        hist = deque(maxlen=args.L)
        anchor = int(rng.integers(args.L + 20, max_frames - 20))
        done = False
        frame = 0
        while not done and frame < min(anchor + 40, max_frames):
            frame += 1
            if policy_tl is not None:
                actions = _policy_actions(obs, tl_set, policy_tl, policy_cav)
            else:
                actions = mod._sample_actions(env, obs, tl_set)
            obs, _, global_done = mod._step_env(env, actions)
            if obs is None:
                break
            hist.append(_raw_features(
                api, env, tl_ids, edge_map, n_edges, c_pa, num_observed
            ))
            done = bool(global_done)

            green_indices = [
                i for i in range(len(tl_ids))
                if _is_green(env, api, tl_ids, i)
            ]
            if frame >= anchor and len(hist) == args.L and green_indices:
                if args.tl_mode == "all":
                    tl_indices = list(green_indices)
                    cap = int(args.max_tl_per_anchor)
                    if cap > 0 and len(tl_indices) > cap:
                        chosen = rng.choice(tl_indices, size=cap,
                                            replace=False)
                        tl_indices = sorted(int(v) for v in chosen)
                else:
                    tl_indices = [int(rng.choice(green_indices))]
                snap = _snapshot(env)
                _save_and_patch(api, state_path)
                p_now = _pressure_from_api(
                    api, tl_ids, edge_map, out_map, w_max
                )
                X = np.stack(list(hist), axis=0).astype(np.float32)
                start = len(Xs)
                try:
                    for tl_index in tl_indices:
                        for b in (0, 1):
                            Y, Pp = _branch(
                                api, env, tl_ids, edge_map, out_map, w_max,
                                n_edges, c_pa, num_observed, tl_index, b,
                                args.H, args.skip, state_path, snap,
                            )
                            A = np.zeros((args.H, n_actions),
                                         dtype=np.float32)
                            A[0, tl_index] = float(b)
                            Xs.append(X)
                            Ys.append(Y.astype(np.float32))
                            As.append(A)
                            Ps.append(Pp.astype(np.float32))
                            P0s.append(p_now.astype(np.float32))
                            pair_ids.append(ep * len(tl_ids) + tl_index)
                            branches.append(b)
                            ep_ids.append(ep)
                    print(f"[cf] episode {ep + 1}/{args.episodes}: "
                          f"anchor frame {frame}, TLs {tl_indices}")
                except Exception as exc:
                    # A single loadState/branch can kill SUMO on large
                    # networks; drop this episode's partial pairs and keep
                    # the already collected episodes.
                    del Xs[start:], Ys[start:], As[start:]
                    del pair_ids[start:], branches[start:], ep_ids[start:]
                    del Ps[start:], P0s[start:]
                    print(f"[cf] episode {ep + 1}: branch failed, "
                          f"skipped: {exc}")
                _save(partial_path)
                break
        if frame >= max_frames:
            print(f"[cf] episode {ep + 1}: no green anchor, skipped")
        _shutdown_env(env)
        if reporter is not None:
            reporter.update(
                ep + 1, episode=ep + 1, pairs=len(pair_ids),
            )
    if reporter is not None:
        reporter.finish()
    if not Xs:
        raise RuntimeError("no counterfactual pairs collected")
    _save(out_path)
    X_arr = np.stack(Xs, axis=0)
    print(f"[cf] saved {out_path} X={X_arr.shape} "
          f"pairs={len(np.unique(pair_ids))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
