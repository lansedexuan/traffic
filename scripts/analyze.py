#!/usr/bin/env python
"""Aggregate evaluation summaries into a leaderboard.

Scans ``results/**/eval_summary.json`` (written by ``scripts/evaluate.py``),
flattens the aggregate mean/std, writes ``results/leaderboard.csv`` and prints
a compact table.

Usage:
  python scripts/analyze.py
  python scripts/analyze.py --results-dir results --out results/leaderboard.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METRIC_KEYS = [
    "att",
    "delay",
    "delay_paper",
    "fuel_l100km",
    "co2_g_per_km",
    "ttc_lt3",
    "ttc_lt3_per_veh_km",
    "n",
]


def _fmt(v):
    if v is None:
        return ""
    try:
        return f"{float(v):.6g}"
    except (TypeError, ValueError):
        return str(v)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build evaluation leaderboard.")
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--out", default=str(ROOT / "results" / "leaderboard.csv"))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summaries = sorted(results_dir.glob("**/eval_summary.json"))
    if not summaries:
        print(f"[analyze] no eval_summary.json under {results_dir}")
        return 1

    rows = []
    for path in summaries:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[analyze][WARN] failed to read {path}: {exc}")
            continue
        agg = data.get("aggregate", {}) or {}
        run_name = path.parent.name
        if run_name == "eval":
            run_name = path.parent.parent.name
        row = {
            "run": run_name,
            "policy": data.get("policy", "checkpoint"),
            "scenario": data.get("scenario", ""),
            "episodes": data.get("episodes", ""),
            "checkpoint": data.get("checkpoint") or "",
        }
        for k in METRIC_KEYS:
            item = agg.get(k) or {}
            row[f"{k}_mean"] = item.get("mean")
            row[f"{k}_std"] = item.get("std")
        rows.append(row)

    rows.sort(key=lambda r: (str(r["scenario"]), str(r["policy"]), r["run"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["run", "policy", "scenario", "episodes", "checkpoint"]
        + [f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")]
    )
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k)) for k in fieldnames})

    # Compact console table. Prefer the paper-style delay when available.
    header = f"{'run':48s} {'policy':10s} {'scenario':14s} {'delay_p':>10s} {'att':>10s} {'ttc/km':>10s} {'n':>6s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        delay_val = r.get("delay_paper_mean")
        if delay_val is None:
            delay_val = r.get("delay_mean")
        print(
            f"{str(r['run'])[:48]:48s} {str(r['policy']):10s} {str(r['scenario']):14s} "
            f"{_fmt(delay_val):>10s} {_fmt(r.get('att_mean')):>10s} "
            f"{_fmt(r.get('ttc_lt3_per_veh_km_mean')):>10s} {_fmt(r.get('n_mean')):>6s}"
        )

    print(f"\n[analyze] {len(rows)} summaries -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
