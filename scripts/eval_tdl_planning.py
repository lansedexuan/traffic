#!/usr/bin/env python3
"""E3 pilot: PPO top-k action re-ranking with a frozen action-conditioned GA-ACP.

At each control step:
  1. get the PPO policy's action probabilities; take the top-k candidates;
  2. for each candidate, condition the action-conditioned GA-ACP on that action
     held for H steps and predict the one-step-ahead state;
  3. score by predicted occupancy (mean+max, summed over movements) plus an
     optional uncertainty penalty; execute the best candidate.

The policy observation is the standard K-frame stack (no prediction-augment
wrapper); the predictor is used only for re-ranking.
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from cotvts.predictors.ga_acp import GAACP, config_from_payload  # noqa: E402
from tsc_thesis.baselines.tsc_delaylight.full_env import (  # noqa: E402
    FrameStackDelay,
    SCENARIOS,
    TSCDelayLightEnv,
)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vecnorm", required=True)
    ap.add_argument("--predictor", required=True, help="action-conditioned GA-ACP ckpt")
    ap.add_argument("--scenario", default="train_four_345", choices=sorted(SCENARIOS))
    ap.add_argument("--route", default=None, help="route file (e.g. 0.rou.xml); default random")
    ap.add_argument("--model_name", default="etrans", choices=["scnn", "etrans"])
    ap.add_argument("--stack", type=int, default=8)
    ap.add_argument("--delta_time", type=int, default=5)
    ap.add_argument("--num_seconds", type=int, default=4000)
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--margin", type=float, default=0.0,
                    help="relative predicted-improvement margin required to override the policy top-1")
    ap.add_argument("--risk_lambda", type=float, default=0.0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed_start", type=int, default=1001)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    out_dir = ROOT / "artifacts" / "tscdl" / "planning" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    net = SCENARIOS[args.scenario]["default_net"]

    payload = torch.load(args.predictor, map_location="cpu", weights_only=False)
    cfg = config_from_payload(payload)
    predictor = GAACP(cfg)
    predictor.load_state_dict(payload["state_dict"], strict=True)
    predictor.eval()
    mean = torch.as_tensor(payload["norm"]["mean"], dtype=torch.float32)
    std = torch.as_tensor(payload["norm"]["std"], dtype=torch.float32)
    an = payload.get("action_norm")
    a_mean = torch.as_tensor(an["mean"], dtype=torch.float32) if an else None
    a_std = torch.as_tensor(an["std"], dtype=torch.float32) if an else None
    horizon = int(cfg.horizon)
    n_actions = int(cfg.n_actions)

    results = []
    for i in range(args.episodes):
        seed = args.seed_start + i
        trip_path = out_dir / f"seed_{seed}.xml"
        for p in out_dir.glob(f"seed_{seed}*.xml"):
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
            )
            return FrameStackDelay(env, num_stack=args.stack)

        vec = DummyVecEnv([_make])
        vec = VecNormalize.load(args.vecnorm, vec)
        vec.training = False
        vec.norm_reward = False
        model = PPO.load(args.model, env=vec, device="cpu")
        vec.seed(seed)
        obs = vec.reset()
        done = np.array([False])
        steps = 0
        switched = 0
        while not bool(done[0]):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32)
                dist = model.policy.get_distribution(obs_t)
                probs = dist.distribution.probs[0]
                k = min(args.top_k, int(probs.numel()))
                candidates = torch.topk(probs, k).indices.tolist()

                x = torch.as_tensor(obs[0], dtype=torch.float32).reshape(1, args.stack, -1)
                xn = (x - mean) / std
                scores = []
                for a in candidates:
                    a_seq = torch.zeros(1, horizon, n_actions)
                    a_seq[0, :, a] = 1.0
                    a_in = a_seq if a_mean is None else (a_seq - a_mean) / a_std
                    out = predictor(xn, a_in)
                    pred = out.mean[0, 0] * std + mean  # [56] h=1
                    pred = pred.reshape(8, 7)
                    occ = float(pred[:, 1].sum() + pred[:, 2].sum())
                    if args.risk_lambda > 0:
                        q = out.quantiles[0, 0] * std[:, None] + mean[:, None]
                        spread = float((q[:, -1] - q[:, 0]).mean())
                        occ += args.risk_lambda * spread
                    scores.append(occ)
                best_i = int(np.argmin(scores))
                if best_i != 0 and scores[best_i] < scores[0] * (1.0 - args.margin):
                    best = candidates[best_i]
                else:
                    best = candidates[0]
                if best != candidates[0]:
                    switched += 1
            obs, _reward, done, _info = vec.step(np.array([best]))
            steps += 1
        vec.close()

        candidates = sorted(
            out_dir.glob(f"seed_{seed}_*.xml"),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        actual = candidates[0] if candidates else trip_path
        metrics = parse_tripinfo(actual)
        metrics["seed"] = seed
        metrics["steps"] = steps
        metrics["rerank_changes"] = switched
        metrics["change_rate"] = switched / max(steps, 1)
        results.append(metrics)
        print(f"seed {seed}: {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
