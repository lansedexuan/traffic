#!/usr/bin/env python
"""Merge counterfactual npz shards collected in parallel.

Each shard uses disjoint episode seeds; ``episode_ids`` and ``pair_id`` are
remapped so the merged file keeps the collector's pairing contract
(``pair_id = episode * n_tl + tl_index``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    arrays = {}
    meta = None
    ep_offset = 0
    for path in args.inputs:
        with np.load(path) as d:
            if "P" not in d.files or "P0" not in d.files:
                raise RuntimeError(f"{path} has no P/P0; recollect")
            if meta is None:
                meta = {k: d[k] for k in (
                    "L", "H", "C", "C_per_agent", "frame_interval",
                    "action_dim", "num_local_edges", "num_observed",
                    "phase", "feature_version", "tl_ids",
                ) if k in d.files}
                meta["seed"] = int(d["seed"])
            ep = np.asarray(d["episode_ids"], dtype=np.int32)
            n_tl = int(d["P"].shape[2])
            new_ep = ep + ep_offset
            ep_offset = int(new_ep.max()) + 1 if len(new_ep) else ep_offset
            old_pair = np.asarray(d["pair_id"], dtype=np.int64)
            new_pair = new_ep.astype(np.int64) * n_tl + (old_pair % n_tl)
            for k in ("X", "Y", "A", "P", "P0"):
                arrays.setdefault(k, []).append(
                    np.asarray(d[k], dtype=np.float32)
                )
            for k, v in (("pair_id", new_pair),
                         ("branch", np.asarray(d["branch"], dtype=np.int8)),
                         ("episode_ids", new_ep)):
                arrays.setdefault(k, []).append(v)

    merged = {k: np.concatenate(v, axis=0) for k, v in arrays.items()}
    payload = dict(merged)
    if meta:
        payload.update(meta)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        f"merged {len(args.inputs)} shards -> {args.out} "
        f"X={merged['X'].shape} P={merged['P'].shape} "
        f"episodes={len(np.unique(merged['episode_ids']))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
