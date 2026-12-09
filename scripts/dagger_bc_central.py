#!/usr/bin/env python
"""One DAgger round for the centralized BC actor.

The BC policy drives the environment; at every visited state we query the CoTV
expert for the correct per-TL actions and append them to the BC dataset.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "flow" / "examples"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from importlib.machinery import SourceFileLoader  # noqa: E402


class BCModel(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-ckpt", required=True)
    ap.add_argument("--expert-checkpoint", required=True)
    ap.add_argument("--data", required=True, help="existing bc npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenario", default="CoTV_grid_16")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-tl", type=int, default=10)
    args = ap.parse_args()

    evalmod = SourceFileLoader(
        "its_offline_predictor",
        str(ROOT / "evaluation" / "its_offline_predictor.py"),
    ).load_module()
    from flow.utils.registry import make_create_env
    from ray.rllib.policy.policy import Policy
    from cotvts.control.centralized_tl import CentralizedTLWrapper

    payload = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    model = BCModel(payload["input_dim"], payload["out_dim"],
                    payload.get("hidden", 256))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    old = np.load(args.data)
    Xs = [old["obs"].astype(np.float32)]
    Ys = [old["actions"].astype(np.float32)]
    Ms = [old["mask"].astype(np.float32)]
    Es = [old["episode_ids"].astype(np.int32)]
    next_ep = int(Es[0].max()) + 1 if Es[0].size else 0

    flow_params = evalmod._load_flow_params_from_any(args.scenario)
    sim = flow_params.get("sim") or flow_params.get("sim_params")
    sim.restart_instance = True
    sim.render = False
    create_env, _ = make_create_env(params=flow_params, version=0)
    policies = Policy.from_checkpoint(
        str(Path(args.expert_checkpoint).expanduser().resolve()),
        policy_ids=["tl", "cav"],
    )
    pol_tl, pol_cav = policies["tl"], policies["cav"]

    for ep in range(args.episodes):
        base = create_env()
        try:
            ret = base.reset()
            base_obs = ret[0] if isinstance(ret, tuple) else ret
            w = CentralizedTLWrapper(
                base, max_tl=args.max_tl, n_features=25,
                obs_mode="raw", raw_dim=64,
            )
            w._build_topology(base_obs)
            tl_ids = list(w._tl_ids)
            horizon = int(getattr(base.env_params, "horizon", 720))
            for step in range(horizon):
                obs_vec = w._obs(base_obs)
                with torch.no_grad():
                    logits = model(torch.from_numpy(obs_vec)[None])
                    bc_acts = (logits > 0).int().squeeze(0).numpy()
                expert = np.zeros(args.max_tl, np.float32)
                mask = np.zeros(args.max_tl, np.float32)
                action_dict = {}
                for i, aid in enumerate(tl_ids[:args.max_tl]):
                    exp_a = pol_tl.compute_single_action(
                        np.asarray(base_obs[aid], np.float32),
                        explore=False,
                    )
                    if isinstance(exp_a, tuple):
                        exp_a = exp_a[0]
                    expert[i] = int(np.asarray(exp_a).ravel()[0])
                    mask[i] = 1.0
                    action_dict[aid] = int(bc_acts[i])
                for aid, ob in base_obs.items():
                    if aid in tl_ids:
                        continue
                    a = pol_cav.compute_single_action(
                        np.asarray(ob, np.float32), explore=False
                    )
                    if isinstance(a, tuple):
                        a = a[0]
                    action_dict[aid] = np.asarray(a, np.float32).reshape(-1)
                Xs.append(obs_vec[None])
                Ys.append(expert[None])
                Ms.append(mask[None])
                Es.append(np.asarray([next_ep + ep], np.int32))
                ret = base.step(action_dict)
                base_obs = ret[0] if isinstance(ret, tuple) else ret
        finally:
            try:
                base.close()
            except Exception:
                pass
        print(f"[dagger] episode {ep + 1}/{args.episodes}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs=np.concatenate(Xs, axis=0),
        actions=np.concatenate(Ys, axis=0),
        mask=np.concatenate(Ms, axis=0),
        episode_ids=np.concatenate(Es, axis=0),
    )
    print(f"[dagger] saved {out} obs={np.concatenate(Xs,0).shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
