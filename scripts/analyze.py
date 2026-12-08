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
import re
import statistics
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
    "aql_m",
    "aql_m_exp",
    "aql_m_zero_incl",
    "aql_m_exp_zero_incl",
    "awt",
    "throughput_veh_h",
    "pfcc_override_rate",
    "pfcc_decisions",
    "pfcc_overrides",
    "pfcc_switch_overrides",
    "pfcc_min_green_blocked",
    "pfcc_max_green_forced",
    "n",
]


def _fmt(v):
    if v is None:
        return ""
    try:
        return f"{float(v):.6g}"
    except (TypeError, ValueError):
        return str(v)


def _parse_run(name: str):
    """Parse run-like or manual eval directory names -> (exp_id, seed)."""
    m = re.match(r"^(E\d+)__.*__s(\d+)__", name)
    if m:
        return m.group(1), int(m.group(2))
    # Manual eval dirs: E05_pbrs_1x6_s42_eval
    m = re.match(r"^(E\d+)_", name)
    seed_m = re.search(r"_s(\d+)(?:_|$)", name)
    if m:
        return m.group(1), int(seed_m.group(1)) if seed_m else None
    # Manual eval dirs: pfcc_e4_1x1_s42_fullmetrics / pfcc_e5_lookahead_1x1_s42
    m = re.match(r"^pfcc_(e\d+)_", name, flags=re.I)
    seed_m = re.search(r"_s(\d+)(?:_|$)", name)
    if m:
        return m.group(1).upper(), int(seed_m.group(1)) if seed_m else None
    if name.startswith("baseline_"):
        return "BASELINE", None
    return "", None


def main() -> int:
    parser = argparse.ArgumentParser(description="Build evaluation leaderboard.")
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--out", default=str(ROOT / "results" / "leaderboard.csv"))
    parser.add_argument("--aggregate", action="store_true",
                        help="aggregate across training seeds (mean±std of seed means)")
    parser.add_argument("--aggregate-out", default=str(ROOT / "results" / "seed_summary.csv"))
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
        # Use mean completion, not any single episode: a stochastic SUMO
        # insertion miss must not invalidate a healthy run.
        rates = [
            float(e["completion_rate"]) for e in data.get("per_episode", [])
            if e.get("completion_rate") is not None
        ]
        mean_rate = (sum(rates) / len(rates)) if rates else None
        thr = agg.get("throughput_veh_h")
        if isinstance(thr, dict):
            thr = thr.get("mean")
        if ((mean_rate is not None and mean_rate < 0.8)
                or float(thr or 0.0) <= 0.0):
            print(f"[analyze][skip-degenerate] {path} "
                  f"(mean completion={mean_rate})")
            continue
        run_name = path.parent.name
        if run_name == "eval":
            run_name = path.parent.parent.name
        # Do not let superseded or smoke evaluations contaminate the tables.
        if "_fixed" in run_name or "smoke" in run_name.lower():
            print(f"[analyze] skip deprecated/smoke: {run_name}")
            continue
        if data.get("episodes") not in (None, 20, "20"):
            print(f"[analyze] skip non-20-episode eval: {run_name}")
            continue
        exp_id, train_seed = _parse_run(run_name)
        eval_git = ((data.get("git") or {}).get("sha") or "")[:8] or "legacy"
        row = {
            "run": run_name,
            "exp_id": exp_id,
            "seed": train_seed,
            "policy": data.get("policy", "checkpoint"),
            "scenario": data.get("scenario", ""),
            "episodes": data.get("episodes", ""),
            "eval_git": eval_git,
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
        ["run", "exp_id", "seed", "policy", "scenario", "episodes",
         "eval_git", "checkpoint"]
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

    if args.aggregate:
        groups = {}
        for r in rows:
            key = (r.get("exp_id") or r["run"], r["scenario"],
                   r["policy"], r.get("eval_git", "legacy"))
            groups.setdefault(key, []).append(r)
        summary_rows = []
        for (exp_id, scenario, policy, eval_git), group in sorted(groups.items()):
            # A run/eval should contribute one row per training seed.  Keep
            # the latest duplicate (e.g. a re-evaluation) instead of counting
            # the same seed twice.
            dedup = {}
            for r in group:
                skey = r["seed"] if r["seed"] is not None else r["run"]
                if skey not in dedup or str(r["run"]) > str(dedup[skey]["run"]):
                    dedup[skey] = r
            group = list(dedup.values())
            outrow = {
                "exp_id": exp_id,
                "scenario": scenario,
                "policy": policy,
                "eval_git": eval_git,
                "n_seeds": len(group),
                "seeds": ",".join(str(r["seed"]) for r in group if r["seed"] is not None),
            }
            for k in METRIC_KEYS:
                vals = [
                    r[f"{k}_mean"] for r in group
                    if r.get(f"{k}_mean") is not None
                ]
                if vals:
                    outrow[f"{k}_mean"] = sum(vals) / len(vals)
                    outrow[f"{k}_std"] = (
                        statistics.stdev(vals) if len(vals) > 1 else 0.0
                    )
                else:
                    outrow[f"{k}_mean"] = None
                    outrow[f"{k}_std"] = None
            outrow["runs"] = ",".join(r["run"] for r in group)
            summary_rows.append(outrow)

        agg_out = Path(args.aggregate_out)
        agg_out.parent.mkdir(parents=True, exist_ok=True)
        agg_fields = (
            ["exp_id", "scenario", "policy", "eval_git", "n_seeds", "seeds"]
            + [f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")]
            + ["runs"]
        )
        with open(agg_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=agg_fields)
            writer.writeheader()
            for row in summary_rows:
                writer.writerow({k: _fmt(row.get(k)) for k in agg_fields})

        print("\n=== Seed aggregate (mean of per-seed means ± std across seeds) ===")
        print(f"{'exp':6s} {'scenario':14s} {'policy':10s} {'git':8s} {'seeds':5s} {'delay_p':>18s} {'att':>18s} {'ttc/km':>18s}")
        for r in summary_rows:
            def pm(k):
                m, s = r.get(f"{k}_mean"), r.get(f"{k}_std")
                return f"{m:.3f}±{s:.3f}" if m is not None else "-"
            print(
                f"{str(r['exp_id']):6s} {str(r['scenario']):14s} {str(r['policy']):10s} "
                f"{str(r['eval_git']):8s} {str(r['n_seeds']):5s} "
                f"{pm('delay_paper'):>18s} {pm('att'):>18s} "
                f"{pm('ttc_lt3_per_veh_km'):>18s}"
            )
        print(f"\n[analyze] seed aggregate -> {agg_out}")

    print(f"\n[analyze] {len(rows)} summaries -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
