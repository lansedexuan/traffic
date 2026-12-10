#!/usr/bin/env python
"""B3 gate: per-TL pressure action-ranking from a GA-ACP pressure head.

Runs ``scripts/action_ranking.py --pressure`` for every controlled TL and
summarizes the paired pressure correlation.  Gate (docs/15 R3): median per-TL
paired corr >= 0.2 and mean sign accuracy >= 0.55.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-tl", type=int, default=6)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    rows = []
    for tl in range(args.n_tl):
        cmd = [
            sys.executable, "scripts/action_ranking.py",
            "--data", args.data, "--ckpt", args.ckpt,
            "--pressure", "--tl-index", str(tl),
            "--device", args.device,
        ]
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise RuntimeError(f"action_ranking failed for tl={tl}")
        # The script prints JSON followed by a saved-path line.
        text = proc.stdout.strip()
        start = text.find("{")
        end = text.rfind("}")
        payload = json.loads(text[start:end + 1])
        pr = payload["pressure"]
        paired = pr.get("paired", {})
        rows.append({
            "tl": tl,
            "corr": float(pr["corr"]),
            "sign_accuracy": float(pr["sign_accuracy"]),
            "paired_corr": float(paired.get("corr", float("nan"))),
            "paired_sign_accuracy": float(
                paired.get("sign_accuracy", float("nan"))
            ),
            "n": int(pr["n"]),
            "n_pairs": int(paired.get("n_pairs", 0)),
        })

    corrs = np.asarray([r["paired_corr"] for r in rows], dtype=float)
    signs = np.asarray(
        [r["paired_sign_accuracy"] for r in rows], dtype=float
    )
    summary = {
        "per_tl": rows,
        "median_paired_corr": float(np.nanmedian(corrs)),
        "mean_paired_corr": float(np.nanmean(corrs)),
        "median_paired_sign_accuracy": float(np.nanmedian(signs)),
        "gate_corr_0.2": bool(np.nanmedian(corrs) >= 0.2),
        "gate_sign_0.55": bool(np.nanmedian(signs) >= 0.55),
    }
    summary["pass"] = bool(
        summary["gate_corr_0.2"] and summary["gate_sign_0.55"]
    )
    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"saved -> {args.out_json}")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
