#!/usr/bin/env python3
"""Sanity check: GA-ACP skill when conditioned on "hold current phase".

The predictor is trained on future actions taken by the v2 policy.  At PPO
inference the future actions are unknown, so PredictionAugment conditions on
the current phase held for H steps.  This script measures that counterfactual
input against the actual future states on the validation episodes.

If the counterfactual skill is <= 0, appending the prediction is not justified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cotvts.predictors.ga_acp import GAACP, config_from_payload  # noqa: E402
from tsc_thesis.baselines.tsc_delaylight.full_models import phase_masks  # noqa: E402


def main() -> int:
    data = ROOT / "data/processed/TDL_train_four_345_ds_v1.npz"
    ckpt = ROOT / "checkpoints/tdl_ga_acp_v1.pt"
    d = np.load(data)
    X = np.asarray(d["X"], dtype=np.float32)
    Y = np.asarray(d["Y"], dtype=np.float32)
    ep = np.asarray(d["episode_ids"], dtype=np.int64)

    eps = np.unique(ep)
    n_val = max(1, int(round(len(eps) * 0.2)))
    val_eps = set(eps[-n_val:].tolist())
    val = np.array([int(e) in val_eps for e in ep])
    Xv, Yv = X[val], Y[val]

    n, k, _ = Xv.shape
    xr = Xv.reshape(n, k, 8, 7)
    green = xr[:, -1, :, 6]  # is_green of the last observed frame
    masks = phase_masks(4)
    phase = np.argmax(green @ masks.T, axis=1)
    h = Yv.shape[1]
    a = np.eye(4, dtype=np.float32)[phase][:, None, :]
    a = np.repeat(a, h, axis=1)

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = config_from_payload(payload)
    model = GAACP(cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    mean = np.asarray(payload["norm"]["mean"], dtype=np.float32)
    std = np.asarray(payload["norm"]["std"], dtype=np.float32)
    an = payload["action_norm"]
    xn = (Xv - mean) / std
    an_ = (a - np.asarray(an["mean"], dtype=np.float32)) / np.asarray(an["std"], dtype=np.float32)
    with torch.no_grad():
        pred = model(
            torch.from_numpy(xn), torch.from_numpy(an_)
        ).mean.numpy()
    pred = pred * std + mean

    print(f"val windows: {len(Xv)} (episodes {sorted(val_eps)})")
    for hh in range(h):
        mae = float(np.mean(np.abs(pred[:, hh] - Yv[:, hh])))
        pers = float(np.mean(np.abs(Yv[:, hh] - Xv[:, -1])))
        print(f"h={hh+1}: model_MAE={mae:.4f} persist={pers:.4f} skill={1-mae/pers:+.3f}")
    mae = float(np.mean(np.abs(pred - Yv)))
    pers = float(np.mean(np.abs(Yv - Xv[:, -1][:, None, :])))
    print(f"overall: model_MAE={mae:.4f} persist={pers:.4f} skill={1-mae/pers:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
