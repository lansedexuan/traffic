"""Deterministic tripinfo evaluation for the full TSC-DelayLight baseline.

Usage::

    SUMO_HOME=/usr/share/sumo PYTHONPATH=/usr/share/sumo/tools:src \
    python src/tsc_thesis/baselines/tsc_delaylight/eval_full.py \
      --model artifacts/tscdl/tdl_full_.../model/best_model.zip \
      --vecnorm artifacts/tscdl/tdl_full_.../model/vec_normalize.pkl \
      --scenario train_four_345 --model_name inference_scnn \
      --episodes 20 --seed_start 1001 --tag tdl_full_eval
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from tsc_thesis.baselines.tsc_delaylight.full_env import FrameStackDelay, SCENARIOS, TSCDelayLightEnv
from tsc_thesis.baselines.tsc_delaylight.full_models import phase_masks, safe_judge
from tsc_thesis.methods.delay_fill import DelayFill
from tsc_thesis.methods.prediction_augment import PredictionAugment


def parse_tripinfo(path: Path) -> dict:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return {"num_vehicles": 0}
    wait = [float(t.get("waitingTime", 0.0)) for t in trips]
    dur = [float(t.get("duration", 0.0)) for t in trips]
    loss = [float(t.get("timeLoss", 0.0)) for t in trips]
    return {
        "num_vehicles": len(trips),
        "waiting_time_mean": float(np.mean(wait)),
        "duration_mean": float(np.mean(dur)),
        "time_loss_mean": float(np.mean(loss)),
    }


def parse_statistic(path: Path) -> dict:
    """Read SUMO statistic-output vehicleTripStatistics (paper's metric)."""
    root = ET.parse(path).getroot()
    for vts in root.iter("vehicleTripStatistics"):
        return {
            "stat_waiting_time": float(vts.get("waitingTime", "nan")),
            "stat_time_loss": float(vts.get("timeLoss", "nan")),
            "stat_duration": float(vts.get("duration", "nan")),
        }
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vecnorm", required=True)
    ap.add_argument("--scenario", default="train_four_345", choices=sorted(SCENARIOS))
    ap.add_argument("--model_name", default="etrans", choices=["scnn", "etrans"])
    ap.add_argument("--refine", type=int, default=1, help="apply Paper Algorithm 1 action refinement")
    ap.add_argument("--predictor", type=str, default=None,
                    help="GA-ACP checkpoint; must match the policy's augmented observation")
    ap.add_argument("--delay_fill_predictor", type=str, default=None,
                    help="action-conditioned GA-ACP; fill the D delayed frames")
    ap.add_argument("--delay_fill_mode", default="gaacp", choices=["gaacp", "repeat"],
                    help="gaacp: predict the D missing frames; repeat: hold the last "
                         "actual delayed frame (naive ablation; no predictor needed)")
    ap.add_argument("--statistic", type=int, default=0,
                    help="also write SUMO statistic-output (paper metric) and print it")
    ap.add_argument("--theta_t", type=float, default=115.0)
    ap.add_argument("--theta_o", type=float, default=0.1,
                    help="occupancy threshold; D=0 uses ~0.1 (paper Fig. 11(b): larger is worse at D=0)")
    ap.add_argument("--net", default=None)
    ap.add_argument("--route", default=None)
    ap.add_argument("--num_seconds", type=int, default=3600)
    ap.add_argument("--delta_time", type=int, default=5)
    ap.add_argument("--stack", type=int, default=8)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=1001)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    # tshub logs every simulation step at INFO; silence for batch evaluation.
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    out_dir = ROOT / "artifacts" / "tscdl" / "eval_full" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    net = args.net or SCENARIOS[args.scenario]["default_net"]

    results = []
    for i in range(args.episodes):
        seed = args.seed_start + i
        trip_path = out_dir / f"seed_{seed}.xml"
        stat_path = out_dir / f"seed_{seed}.stat.xml"
        for p in (trip_path, stat_path):
            if p.exists():
                p.unlink()

        def _make():
            env = TSCDelayLightEnv(
                scenario=args.scenario,
                net=net,
                route=args.route,
                num_seconds=args.num_seconds,
                delta_time=args.delta_time,
                seed=seed,
                trip_info=str(trip_path),
                statistic_output=str(stat_path) if args.statistic else None,
            )
            env = FrameStackDelay(env, num_stack=args.stack, num_delayed=args.delay)
            if args.predictor:
                env = PredictionAugment(env, ckpt=args.predictor)
            if args.delay_fill_predictor or args.delay_fill_mode == "repeat":
                env = DelayFill(env, ckpt=args.delay_fill_predictor, delay=args.delay,
                                mode=args.delay_fill_mode)
            return env

        vec = DummyVecEnv([_make])
        vec = VecNormalize.load(args.vecnorm, vec)
        vec.training = False
        vec.norm_reward = False
        model = PPO.load(args.model, env=vec, device="cpu")
        vec.seed(seed)
        obs = vec.reset()
        masks = phase_masks(SCENARIOS[args.scenario]["num_phases"])
        phase_time = np.zeros(len(masks), dtype=np.float32)
        done = np.array([False])
        while not bool(done[0]):
            action, _ = model.predict(obs, deterministic=True)
            if args.refine:
                # Prediction-augmented/filled observations end with forecast
                # frames; the refinement must use the actual last observed frame.
                if args.delay_fill_predictor or args.delay_fill_mode == "repeat":
                    # Use the last actual delayed frame when it is still inside
                    # the K-frame window; for delay > K every frame is filled.
                    idx = args.delay + 1 if args.delay + 1 <= obs.shape[1] else 1
                    last_obs = obs[0, -idx]
                elif args.predictor:
                    last_obs = obs[0, -2]
                else:
                    last_obs = obs[0, -1]
                refined, phase_time = safe_judge(
                    int(action[0]),
                    np.asarray(last_obs, dtype=np.float32),
                    phase_time,
                    masks,
                    theta_t=args.theta_t,
                    theta_o=args.theta_o,
                    delta_t=args.delta_time,
                )
                action = np.array([refined], dtype=action.dtype)
            obs, _reward, done, _info = vec.step(action)
        vec.close()

        candidates = sorted(
            out_dir.glob(f"seed_{seed}_*.xml"),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        actual = candidates[0] if candidates else trip_path
        if not actual.exists():
            print(f"seed {seed}: missing tripinfo {actual}")
            continue
        metrics = parse_tripinfo(actual)
        metrics["seed"] = seed
        if args.statistic:
            stat_candidates = sorted(
                out_dir.glob(f"seed_{seed}*.stat*.xml"),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            stat_file = stat_candidates[0] if stat_candidates else stat_path
            metrics.update(parse_statistic(stat_file))
        results.append(metrics)
        print(f"seed {seed}: {metrics}")

    keys = ["waiting_time_mean", "duration_mean", "time_loss_mean", "num_vehicles"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    print(json.dumps(summary, indent=2))
    (out_dir / "summary.json").write_text(
        json.dumps({"tag": args.tag, "scenario": args.scenario, "summary": summary, "episodes": results}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
