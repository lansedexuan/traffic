#!/usr/bin/env python
"""Collect a CoTV forecasting dataset (X/Y/A) and write a manifest.

The heavy lifting lives in ``evaluation/its_offline_predictor.py``; this
wrapper gives a stable CLI and records sha256/shapes/source for reproducibility.

Example:
  python scripts/collect_dataset.py \
    --exp flow.examples.exp_configs.rl.multiagent.CoTV_grid \
    --episodes 10 --L 24 --H 6 --skip 2 --seed 42 \
    --out data/processed/CoTV_1x1grid_ds_v3.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT
        ).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description="Collect X/Y/A forecasting data.")
    p.add_argument("--exp", required=True,
                   help="exp config name or dotted path, e.g. CoTV_grid")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--L", type=int, default=24)
    p.add_argument("--H", type=int, default=6)
    p.add_argument("--skip", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--phase", action="store_true",
                   help="append one normalized signal-phase feature per TL")
    p.add_argument("--tl-policy", choices=["phase", "random"], default="phase",
                   help="signal action policy: semimarkov random greens "
                        "(phase) or legacy per-second Bernoulli (random)")
    p.add_argument("--min-green", type=int, default=8)
    p.add_argument("--max-green", type=int, default=20)
    p.add_argument("--num-observed", type=int, default=1,
                   help="vehicles per edge used for speed/queue aggregation")
    p.add_argument("--num-local-edges", type=int, default=0,
                   help="override edges per TL (0 = env/max)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    mod = SourceFileLoader(
        "its_offline_predictor",
        str(ROOT / "evaluation" / "its_offline_predictor.py"),
    ).load_module()
    mod.collect_windows_real(
        args.exp, args.episodes, args.L, args.H,
        out_path=args.out, skip=args.skip, seed=args.seed,
        phase=bool(args.phase), tl_policy=args.tl_policy,
        min_green=args.min_green, max_green=args.max_green,
        num_observed=int(args.num_observed),
        num_local_edges_override=(
            int(args.num_local_edges) if args.num_local_edges > 0 else None
        ),
    )

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    d = np.load(out)
    manifest = {
        "name": out.stem,
        "path": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
        "sha256": _sha256(out),
        "shape": {k: list(d[k].shape)
                  for k in ("X", "Y", "A", "episode_ids") if k in d.files},
        "meta": {k: (int(d[k]) if np.ndim(d[k]) == 0 else None)
                 for k in ("L", "H", "C", "C_per_agent", "frame_interval",
                           "action_dim", "seed") if k in d.files},
        "source": {"exp": args.exp, "episodes": args.episodes,
                   "L": args.L, "H": args.H, "skip": args.skip,
                   "seed": args.seed, "phase": bool(args.phase),
                   "tl_policy": args.tl_policy,
                   "min_green": args.min_green,
                   "max_green": args.max_green},
        "collector_git_sha": _git_sha(),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    mdir = ROOT / "manifests" / "datasets"
    mdir.mkdir(parents=True, exist_ok=True)
    mpath = mdir / f"{out.stem}.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    print(f"[manifest] {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
