#!/usr/bin/env python
"""Evaluate a predictor's counterfactual action ranking on held-out windows.

For each window we compare two first-step TL actions (hold vs switch) while
keeping the remaining action sequence fixed.  The predicted queue-effect is
compared with the realised future queue change.  A useful control predictor
must have a positive per-sample correlation; a model that only learns the
average action effect can still have a near-zero/negative correlation.

Example:
  python scripts/action_ranking.py \
    --data data/processed/CoTV_1x1grid_phase_test_s123.npz \
    --ckpt checkpoints/ga_acp_1x1_phase_causal_s42_e80.pt \
    --out-json results/action_ranking_1x1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cotvts.control.ga_acp_runtime import GAACPRuntime  # noqa: E402
from cotvts.control.lookahead import score_forecast  # noqa: E402
from cotvts.predictors.train import _variable_indices, load_npz  # noqa: E402


def _aggregate(x: np.ndarray, how: str) -> np.ndarray:
    # x: [N,H,nq] -> [N]
    if how == "mean":
        return x.mean(axis=(1, 2))
    if how == "max":
        return x.max(axis=2).mean(axis=1)
    if how == "min":
        return x.min(axis=2).mean(axis=1)
    if how == "range":
        return (x.max(axis=2) - x.min(axis=2)).mean(axis=1)
    raise ValueError(f"unknown aggregation: {how}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--raw-queue", action="store_true",
                   help="skip queue residual calibration (calibration often "
                        "sets queue alpha=0 and hides action effects)")
    p.add_argument("--tl-index", type=int, default=0,
                   help="which TL action dimension to counterfactually flip")
    p.add_argument("--target-tl-queue", action="store_true",
                   help="paired metric: compare only the intervened TL's "
                        "queue channels (pair_id %% n_tl), not all queues")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    X, Y, A, meta = load_npz(args.data)
    qidx = _variable_indices(X.shape[-1], meta.get("C_per_agent"))[2]
    base = X[:, -1, :][:, qidx]
    rt = GAACPRuntime(
        args.ckpt, device=args.device,
        calibrate_queue=not bool(args.raw_queue),
    )
    tl_index = int(args.tl_index)
    if tl_index < 0 or tl_index >= A.shape[-1] - 1:
        raise ValueError(
            f"tl-index {tl_index} outside TL range 0..{A.shape[-1] - 2}"
        )
    a0 = A.copy(); a0[:, 0, tl_index] = 0.0
    a1 = A.copy(); a1[:, 0, tl_index] = 1.0
    m0, _ = rt.predict(X, a0)
    m1, _ = rt.predict(X, a1)
    actual_action = A[:, 0, tl_index]

    out = {}
    for how in ("mean", "max", "min", "range"):
        pred = _aggregate(m1[:, :, qidx], how) - _aggregate(m0[:, :, qidx], how)
        # realised future change relative to the last observed frame,
        # aggregated per horizon then averaged over horizons.
        y = Y[:, :, qidx] - base[:, None, :]
        act = _aggregate(y, how)
        corr = float(np.corrcoef(pred, act)[0, 1]) if pred.std() > 0 else 0.0
        sign_acc = float(np.mean(np.sign(pred) == np.sign(act)))
        out[how] = {
            "corr": corr,
            "sign_accuracy": sign_acc,
            "pred_mean": float(pred.mean()),
            "actual_mean": float(act.mean()),
            "pred_std": float(pred.std()),
            "actual_std": float(act.std()),
            "switch_lower_frac": float((pred < 0).mean()),
            "n": int(len(pred)),
        }
        # Also report the realised contrast by observed action, which is
        # causal because actions were randomised during collection.
        out[how]["actual_hold_mean"] = float(act[actual_action == 0].mean())
        out[how]["actual_switch_mean"] = float(act[actual_action == 1].mean())
        out[how]["pred_hold_mean"] = float(pred[actual_action == 0].mean())
        out[how]["pred_switch_mean"] = float(pred[actual_action == 1].mean())

    # Paired counterfactual data: each pair has identical X and A differing
    # only at the first future frame.  The planner's score difference must
    # predict the realised Y difference.
    pair_path = Path(args.data)
    with np.load(pair_path) as d:
        pair_ids = (np.asarray(d["pair_id"], dtype=np.int64)
                    if "pair_id" in d.files else None)
    if pair_ids is not None:
        mean_pred, quant_pred = rt.predict(X, A)
        scores = score_forecast(
            mean_pred, quant_pred, rt.queue_indices(),
            rt.config.quantiles,
        )
        paired = {}
        c_pa = meta.get("C_per_agent")
        for how in ("mean", "max", "min", "range"):
            pred_d, act_d = [], []
            for pid in np.unique(pair_ids):
                rows = np.where(pair_ids == pid)[0]
                if len(rows) != 2:
                    continue
                i0, i1 = rows[0], rows[1]
                pred_d.append(float(scores[i1] - scores[i0]))
                q_use = qidx
                if args.target_tl_queue and c_pa:
                    # pair_id = episode * n_tl + intervened_tl (collector
                    # protocol); score the target TL's own approaches.
                    n_tl = X.shape[-1] // int(c_pa)
                    tl = int(pid) % n_tl
                    q_arr = np.asarray(qidx, dtype=np.int64)
                    q_use = q_arr[(q_arr // int(c_pa)) == tl]
                y0 = _aggregate(Y[i0:i0 + 1, :, q_use], how)[0]
                y1 = _aggregate(Y[i1:i1 + 1, :, q_use], how)[0]
                act_d.append(float(y1 - y0))
            pred_d = np.asarray(pred_d, dtype=np.float32)
            act_d = np.asarray(act_d, dtype=np.float32)
            corr = (float(np.corrcoef(pred_d, act_d)[0, 1])
                    if pred_d.std() > 0 and act_d.std() > 0 else 0.0)
            paired[how] = {
                "corr": corr,
                "sign_accuracy": float(np.mean(
                    np.sign(pred_d) == np.sign(act_d)
                )),
                "n_pairs": int(len(pred_d)),
                "pred_diff_mean": float(pred_d.mean()),
                "actual_diff_mean": float(act_d.mean()),
            }
        out["paired"] = paired

    out["tl_index"] = tl_index
    print(json.dumps(out, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(out, indent=2), encoding="utf-8"
        )
        print(f"saved -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
