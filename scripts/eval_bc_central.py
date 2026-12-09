#!/usr/bin/env python
"""Closed-loop evaluation of the BC centralized graph actor.

TL actions come from the BC model; CAV actions come from a frozen CoTV
checkpoint (same as the expert).  Reports throughput/completion first, then the
five CoTV metrics, so a BC policy that loses vehicles cannot be mistaken for a
good controller.
"""
from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--cav-checkpoint", required=True)
    ap.add_argument("--scenario", default="CoTV_grid_16")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=1001)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tl", type=int, default=10)
    args = ap.parse_args()

    evalmod = SourceFileLoader(
        "evalmod", str(ROOT / "scripts" / "evaluate.py")
    ).load_module()
    from flow.utils.registry import make_create_env
    from ray.rllib.policy.policy import Policy
    from cotvts.control.centralized_tl import CentralizedTLWrapper

    payload = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    model = BCModel(payload["input_dim"], payload["out_dim"],
                    payload.get("hidden", 256))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    flow_params = evalmod.load_flow_params(args.scenario)
    sim = flow_params["sim"]
    sim.restart_instance = False
    sim.render = False
    create_env, _ = make_create_env(params=flow_params, version=0)
    policies = Policy.from_checkpoint(
        str(Path(args.cav_checkpoint).expanduser().resolve()),
        policy_ids=["cav"],
    )
    pol_cav = policies["cav"]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for ep in range(args.episodes):
        seed = args.seed_start + ep
        ep_dir = (out_root / f"seed_{seed}").resolve()
        ep_dir.mkdir(parents=True, exist_ok=True)
        sim.emission_path = str(ep_dir)
        sim.seed = seed
        os.environ["SUMO_SEED"] = str(seed)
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
                    acts = (logits > 0).int().squeeze(0).numpy()
                action_dict = {}
                for i, aid in enumerate(tl_ids[:args.max_tl]):
                    action_dict[aid] = int(acts[i])
                for aid, ob in base_obs.items():
                    if aid in tl_ids:
                        continue
                    a = pol_cav.compute_single_action(
                        np.asarray(ob, np.float32), explore=False
                    )
                    if isinstance(a, tuple):
                        a = a[0]
                    action_dict[aid] = np.asarray(a, np.float32).reshape(-1)
                ret = base.step(action_dict)
                base_obs = ret[0] if isinstance(ret, tuple) else ret
                done = bool(
                    isinstance(ret[2], dict)
                    and ret[2].get("__all__", False)
                )
                if done:
                    break
        finally:
            try:
                base.close()
            except Exception:
                pass
        files = sorted(ep_dir.glob("*"))
        def _largest(tag):
            cand = [p for p in files if p.name.endswith(tag)]
            return max(cand, key=lambda p: p.stat().st_size) if cand else None
        trip = _largest("-tripinfo.xml")
        queue = _largest("-queue.xml")
        ssm = _largest("-ssm.xml")
        trip_m = evalmod.parse_tripinfo(trip) if trip else {}
        queue_m = evalmod.parse_queue(queue) if queue else {}
        ttc = evalmod.count_ttc_conflicts(ssm) if ssm else 0
        total_veh = 240
        n = int(trip_m.get("n") or 0)
        rec = dict(
            seed=seed,
            n=n,
            completion_rate=n / total_veh,
            throughput_veh_h=n / max(1, horizon) * 3600.0,
            att=trip_m.get("att"),
            delay_paper=trip_m.get("delay_paper"),
            fuel_l100km=trip_m.get("fuel_l100km"),
            co2_g_per_km=trip_m.get("co2_g_per_km"),
            ttc_lt3=ttc,
            queue=queue_m,
        )
        rows.append(rec)
        print(f"[bc-eval] seed {seed}: n={n} ({n/total_veh:.0%}) "
              f"att={rec['att']} delay={rec['delay_paper']} ttc={ttc}")
    def _mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    summary = {
        "n_episodes": len(rows),
        "completion_mean": float(np.mean([r["completion_rate"] for r in rows])),
        "throughput_mean": float(np.mean([r["throughput_veh_h"] for r in rows])),
        "att_mean": _mean("att"),
        "delay_mean": _mean("delay_paper"),
        "fuel_mean": _mean("fuel_l100km"),
        "co2_mean": _mean("co2_g_per_km"),
        "ttc_mean": _mean("ttc_lt3"),
        "per_episode": rows,
    }
    (out_root / "bc_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
