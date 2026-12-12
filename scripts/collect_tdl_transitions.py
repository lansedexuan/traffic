#!/usr/bin/env python3
"""Collect (past stack, action, future states/actions) transitions from the
TSC-DelayLight tshub environment for action-conditioned predictor training.

Output: one compressed .npz per episode under --out.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsc_thesis.baselines.tsc_delaylight.full_env import (  # noqa: E402
    SCENARIOS,
    FrameStackDelay,
    TSCDelayLightEnv,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="train_four_345", choices=sorted(SCENARIOS))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=2001)
    ap.add_argument("--stack", type=int, default=8)
    ap.add_argument("--delta_time", type=int, default=5)
    ap.add_argument("--num_seconds", type=int, default=None, help="default: scenario config (real scenarios use absolute SUMO end)")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--model", default=None, help="optional PPO .zip; default random policy")
    ap.add_argument("--epsilon", type=float, default=1.0, help="random action probability")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # tshub logs every simulated step at INFO/DEBUG; silence for throughput.
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    net = SCENARIOS[args.scenario]["default_net"]
    num_phases = SCENARIOS[args.scenario]["num_phases"]

    model = None
    if args.model:
        from stable_baselines3 import PPO

        model = PPO.load(args.model, device="cpu")

    rng = np.random.default_rng(args.seed_start)
    for ep in range(args.episodes):
        seed = args.seed_start + ep
        env = TSCDelayLightEnv(
            scenario=args.scenario,
            net=net,
            num_seconds=args.num_seconds,
            delta_time=args.delta_time,
            seed=seed,
        )
        env = FrameStackDelay(env, num_stack=args.stack)
        obs, _info = env.reset()
        obs_list, act_list, rew_list = [], [], []
        done = False
        while not done:
            if model is not None and rng.random() >= args.epsilon:
                action = int(model.predict(obs, deterministic=True)[0])
            else:
                action = int(rng.integers(num_phases))
            next_obs, reward, terminated, truncated, _info = env.step(action)
            obs_list.append(np.asarray(obs, dtype=np.float32))
            act_list.append(action)
            rew_list.append(float(reward))
            obs = next_obs
            done = bool(terminated or truncated)
        env.close()

        obs_arr = np.stack(obs_list)  # [T, K, 8, 7]
        act_arr = np.asarray(act_list, dtype=np.int64)
        rew_arr = np.asarray(rew_list, dtype=np.float32)

        # Window index t: past=obs_arr[t]; future states = latest frame of
        # obs_arr[t+h] for h=1..H; future actions = act_arr[t:t+H].
        T = len(act_arr)
        H = args.horizon
        idx = np.arange(max(T - H, 0))
        if len(idx) == 0:
            continue
        past = obs_arr[idx]
        future_states = np.stack(
            [obs_arr[idx + h, -1] for h in range(1, H + 1)], axis=1
        )  # [N, H, 8, 7]
        future_actions = np.stack(
            [act_arr[idx + h] for h in range(H)], axis=1
        )  # [N, H]
        future_rewards = np.stack(
            [rew_arr[idx + h] for h in range(H)], axis=1
        )  # [N, H]

        path = out_dir / f"{args.scenario}_seed{seed}.npz"
        np.savez_compressed(
            path,
            past=past,
            future_states=future_states,
            future_actions=future_actions,
            future_rewards=future_rewards,
            episode_seed=np.int64(seed),
        )
        print(f"[collect] seed {seed}: T={T} windows={len(idx)} -> {path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("SUMO_HOME", "/usr/share/sumo")
    raise SystemExit(main())
