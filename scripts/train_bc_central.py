#!/usr/bin/env python
"""Behavior-clone the CoTV expert into the centralized canonical-graph actor."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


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
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--pos-weight", type=float, default=2.0,
                    help="BCE positive-class weight for rare switch actions")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    d = np.load(args.data)
    X = d["obs"].astype(np.float32)
    Y = d["actions"].astype(np.float32)
    M = d["mask"].astype(np.float32)
    ep = d["episode_ids"]
    eps = np.unique(ep)
    n_val = max(1, int(round(len(eps) * args.val_frac)))
    val_eps = set(eps[-n_val:].tolist())
    tr = np.array([e not in val_eps for e in ep])
    va = ~tr
    print(f"[bc] train={tr.sum()} val={va.sum()} dim={X.shape[1]} out={Y.shape[1]}")

    model = BCModel(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.full((Y.shape[1],), float(args.pos_weight)),
    )
    Xt = torch.from_numpy(X[tr]); Yt = torch.from_numpy(Y[tr]); Mt = torch.from_numpy(M[tr])
    Xv = torch.from_numpy(X[va]); Yv = torch.from_numpy(Y[va]); Mv = torch.from_numpy(M[va])
    n = Xt.shape[0]
    for ep_i in range(args.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            logits = model(Xt[idx])
            loss = (loss_fn(logits, Yt[idx]) * Mt[idx]).sum() / Mt[idx].sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        if (ep_i + 1) % 10 == 0 or ep_i == 0:
            with torch.no_grad():
                logits = model(Xv)
                vl = (loss_fn(logits, Yv) * Mv).sum() / Mv.sum().clamp_min(1.0)
                pred = (logits > 0).float()
                acc = (((pred == Yv).float() * Mv).sum() / Mv.sum().clamp_min(1.0))
                # accuracy on expert switches (action=1) and holds (0)
                one = ((pred == 1) & (Yv == 1) & (Mv == 1)).sum().float()
                one_tot = ((Yv == 1) & (Mv == 1)).sum().float().clamp_min(1)
                zero = ((pred == 0) & (Yv == 0) & (Mv == 1)).sum().float()
                zero_tot = ((Yv == 0) & (Mv == 1)).sum().float().clamp_min(1)
            print(f"[bc] ep{ep_i+1:03d} train_loss={tot/n:.4f} val_loss={float(vl):.4f} "
                  f"acc={float(acc):.4f} switch_acc={float(one/one_tot):.4f} "
                  f"hold_acc={float(zero/zero_tot):.4f}")
    # final per-TL accuracy on validation
    with torch.no_grad():
        pred = (model(Xv) > 0).float()
        for j in range(Y.shape[1]):
            m = Mv[:, j] > 0
            if m.sum() > 0:
                acc = ((pred[m, j] == Yv[m, j]).float().mean())
                print(f"[bc] tl{j} val_acc={float(acc):.4f} n={int(m.sum())}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": int(X.shape[1]),
        "out_dim": int(Y.shape[1]),
        "hidden": 256,
        "data": str(args.data),
    }, out)
    print(f"[bc] saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
