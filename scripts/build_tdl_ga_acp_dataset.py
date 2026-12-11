#!/usr/bin/env python3
"""Build a GA-ACP training npz from per-episode TDL transition files.

Input (one per episode, from scripts/collect_tdl_transitions.py):
    past            [N, K, 8, 7]
    future_states   [N, H, 8, 7]
    future_actions  [N, H]        (phase indices 0..3)

Output npz fields expected by src/cotvts/predictors/train.py:
    X [N, K, 56], Y [N, H, 56], A [N, H, 4] one-hot,
    L/H/C/C_per_agent/frame_interval/action_dim/episode_ids
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with per-episode *.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-actions", type=int, default=4)
    args = ap.parse_args()

    paths = sorted(glob.glob(str(Path(args.src) / "*.npz")))
    if not paths:
        raise SystemExit(f"no npz files under {args.src}")

    Xs, Ys, As, ep_ids = [], [], [], []
    for ep_idx, path in enumerate(paths):
        with np.load(path) as d:
            past = np.asarray(d["past"], dtype=np.float32)
            fut = np.asarray(d["future_states"], dtype=np.float32)
            act = np.asarray(d["future_actions"], dtype=np.int64)
        n, k, n_mov, n_feat = past.shape
        x = past.reshape(n, k, n_mov * n_feat)
        y = fut.reshape(n, fut.shape[1], n_mov * n_feat)
        a = np.eye(args.n_actions, dtype=np.float32)[act]
        # Label alignment sanity: the next window's last past frame equals
        # this window's first future frame (within one episode).
        if n > 1:
            assert np.allclose(x[1:, -1], y[:-1, 0], atol=1e-5), path
        Xs.append(x)
        Ys.append(y)
        As.append(a)
        ep_ids.append(np.full(n, ep_idx, dtype=np.int64))

    X = np.concatenate(Xs)
    Y = np.concatenate(Ys)
    A = np.concatenate(As)
    ep = np.concatenate(ep_ids)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=X,
        Y=Y,
        A=A,
        L=np.int64(X.shape[1]),
        H=np.int64(Y.shape[1]),
        C=np.int64(X.shape[2]),
        C_per_agent=np.int64(X.shape[2]),
        frame_interval=np.int64(5),
        action_dim=np.int64(A.shape[2]),
        episode_ids=ep,
        feature_version=np.str_("tdl_7feat_8mov_v1"),
    )
    print(
        f"[dataset] episodes={len(paths)} X={X.shape} Y={Y.shape} A={A.shape} "
        f"-> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
