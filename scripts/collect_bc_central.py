#!/usr/bin/env python
"""Collect behavior-cloning data for the warm-start centralized graph actor.

Runs a frozen CoTV checkpoint on a scene, records the canonical graph
observation of CentralizedTLWrapper and the expert per-TL binary actions.
Output npz: obs [N, 190], actions [N, 10], mask [N, 10], episode_ids [N].

Example:
  python scripts/collect_bc_central.py \
    --checkpoint artifacts/runs/E00__CoTV_grid_16__none__hna__s42__20261208-174055/checkpoint \
    --scenario CoTV_grid_16 --episodes 5 --max-tl 10 \
    --out data/processed/bc_central_1x6_s42.npz
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "flow" / "examples"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from importlib.machinery import SourceFileLoader  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scenario", default="CoTV_grid_16")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-tl", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("PYTHONPATH", str(ROOT / "flow" / "examples"))
    mod = SourceFileLoader(
        "its_offline_predictor",
        str(ROOT / "evaluation" / "its_offline_predictor.py"),
    ).load_module()
    from flow.utils.registry import make_create_env
    from ray.rllib.policy.policy import Policy
    from cotvts.control.centralized_tl import CentralizedTLWrapper

    flow_params = mod._load_flow_params_from_any(args.scenario)
    sim = flow_params.get("sim") or flow_params.get("sim_params")
    # BC collection reuses one env across episodes; SUMO must be restarted or
    # later episodes inherit a stale traffic-light/vehicle state (observed as
    # all-zero TL actions after episode 0).
    sim.restart_instance = True
    sim.render = False
    create_env, _ = make_create_env(params=flow_params, version=0)
    base = create_env()
    w = CentralizedTLWrapper(
        base, max_tl=args.max_tl, n_features=25,
        obs_mode="raw", raw_dim=64,
    )
    policies = Policy.from_checkpoint(
        str(Path(args.checkpoint).expanduser().resolve()),
        policy_ids=["tl", "cav"],
    )
    pol_tl, pol_cav = policies["tl"], policies["cav"]

    obs_rows, act_rows, mask_rows, ep_rows = [], [], [], []
    horizon = int(getattr(base.env_params, "horizon", 720))
    for ep in range(args.episodes):
        ret = base.reset()
        base_obs = ret[0] if isinstance(ret, tuple) else ret
        w._build_topology(base_obs)
        tl_ids = list(w._tl_ids)
        done = False
        steps = 0
        while not done and steps < horizon:
            steps += 1
            obs_vec = w._obs(base_obs)
            actions = {}
            act_vec = np.zeros(args.max_tl, np.int64)
            mask_vec = np.zeros(args.max_tl, np.float32)
            for i, aid in enumerate(tl_ids[:args.max_tl]):
                tl_a = pol_tl.compute_single_action(
                    np.asarray(base_obs[aid], np.float32), explore=False
                )
                if isinstance(tl_a, tuple):
                    tl_a = tl_a[0]
                a = int(np.asarray(tl_a).ravel()[0])
                actions[aid] = a
                act_vec[i] = a
                mask_vec[i] = 1.0
            for aid, ob in base_obs.items():
                if aid in tl_ids:
                    continue
                cav_a = pol_cav.compute_single_action(
                    np.asarray(ob, np.float32), explore=False
                )
                if isinstance(cav_a, tuple):
                    cav_a = cav_a[0]
                actions[aid] = np.asarray(
                    cav_a, np.float32
                ).reshape(-1)
            obs_rows.append(obs_vec)
            act_rows.append(act_vec)
            mask_rows.append(mask_vec)
            ep_rows.append(ep)
            ret = base.step(actions)
            base_obs = ret[0] if isinstance(ret, tuple) else ret
            done = bool(ret[2].get("__all__", False)) if len(ret) >= 3 and isinstance(ret[2], dict) else False
        print(f"[bc] episode {ep + 1}/{args.episodes}: steps={steps}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs=np.asarray(obs_rows, np.float32),
        actions=np.asarray(act_rows, np.int64),
        mask=np.asarray(mask_rows, np.float32),
        episode_ids=np.asarray(ep_rows, np.int32),
    )
    print(f"[bc] saved {out} obs={np.asarray(obs_rows).shape}")
    try:
        base.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
