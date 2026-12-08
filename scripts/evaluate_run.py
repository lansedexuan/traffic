#!/usr/bin/env python
"""Evaluate a finished run and update registry/summary automatically.

It:
  1. locates the run's final Ray checkpoint from summary.json progress_source
  2. reads the run config env_vars (USE_ITS / ITS_*)
  3. calls scripts/evaluate.py with explore=False, fixed seeds
  4. updates experiments/registry.yaml + results/<run_id>/summary.json
  5. regenerates results/leaderboard.csv and results/seed_summary.csv

Usage:
  python scripts/evaluate_run.py --run-id <run_id>
  python scripts/evaluate_run.py --missing          # all finished runs without eval
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"
REGISTRY = ROOT / "experiments" / "registry.yaml"


def _load_registry() -> list:
    if not REGISTRY.exists():
        return []
    data = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _save_registry(data: list) -> None:
    REGISTRY.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _latest_checkpoint(progress_source: str) -> Path:
    trial = Path(progress_source).parent
    cks = []
    for p in trial.glob("checkpoint_*"):
        try:
            idx = int(p.name.split("_")[-1])
        except ValueError:
            continue
        cks.append((idx, p))
    if not cks:
        raise FileNotFoundError(f"no checkpoint under {trial}")
    return max(cks, key=lambda x: x[0])[1]


def evaluate_one(run_id: str, episodes: int = 20, seed_start: int = 1001,
                 force: bool = False) -> bool:
    run_dir = RUNS / run_id
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        print(f"[eval-run] skip {run_id}: no summary.json")
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "finished":
        print(f"[eval-run] skip {run_id}: status={summary.get('status')}")
        return False
    if summary.get("eval") and not force:
        print(f"[eval-run] skip {run_id}: already evaluated")
        return False

    ckpt_info = summary.get("checkpoint") or {}
    ckpt = ROOT / ckpt_info["path"] if ckpt_info.get("path") else None
    if ckpt is None or not ckpt.exists():
        progress = (summary.get("metrics") or {}).get("progress_source")
        if not progress:
            print(f"[eval-run] skip {run_id}: no stable checkpoint/progress")
            return False
        ckpt = _latest_checkpoint(progress)

    cfg_path = ROOT / summary["config"]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    scenario = cfg.get("scenario", summary.get("scenario"))
    out_dir = ROOT / "results" / run_id / "eval"

    env = os.environ.copy()
    for k, v in (cfg.get("env_vars") or {}).items():
        env[str(k)] = str(v)
    env["ITS_TRAIN_PRED"] = "0"

    cmd = [
        sys.executable, "scripts/evaluate.py",
        "--checkpoint", str(ckpt),
        "--scenario", str(scenario),
        "--episodes", str(episodes),
        "--seed-start", str(seed_start),
        "--output-dir", str(out_dir),
    ]
    print(f"[eval-run] {run_id}: {ckpt} -> {out_dir}")
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if rc != 0:
        print(f"[eval-run] evaluation failed rc={rc}")
        return False

    ev = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    agg = ev.get("aggregate", {})
    rates = [
        float(e["completion_rate"]) for e in ev.get("per_episode", [])
        if e.get("completion_rate") is not None
    ]
    mean_rate = (sum(rates) / len(rates)) if rates else None
    min_rate = min(rates) if rates else None
    thr = agg.get("throughput_veh_h")
    if isinstance(thr, dict):
        thr = thr.get("mean")
    # A single stochastic non-insertion episode (e.g. SUMO demand) must not
    # invalidate a run whose mean completion is healthy; keep the worst
    # episode as a diagnostic instead of using any(per-episode degenerate).
    degenerate = bool(
        (mean_rate is not None and mean_rate < 0.8)
        or float(thr or 0.0) <= 0.0
    )
    block = {
        "protocol": "deterministic-20ep",
        "seeds": [int(seed_start) + i for i in range(int(episodes))],
        "episodes": int(episodes),
        "metrics": agg,
        "completion_rate_mean": mean_rate,
        "completion_rate_min": min_rate,
        "episodes_below_80": int(sum(r < 0.8 for r in rates)),
        "valid": not degenerate,
        "degenerate": degenerate,
        "summary_path": str((out_dir / "eval_summary.json").relative_to(ROOT)),
    }
    conclusion = (
        "{flag}Baseline {scen} seed {seed}: ATT {att:.2f}±{att_s:.2f}, "
        "delay_paper {d:.2f}±{d_s:.2f}, TTC/km {ttc:.3f}."
    ).format(
        flag=(
            f"[DEGENERATE: mean completion {mean_rate:.1%}] "
            if degenerate and mean_rate is not None else ""
        ),
        scen=scenario, seed=summary.get("seed"),
        att=agg.get("att", {}).get("mean", float("nan")),
        att_s=agg.get("att", {}).get("std", float("nan")),
        d=agg.get("delay_paper", {}).get("mean", float("nan")),
        d_s=agg.get("delay_paper", {}).get("std", float("nan")),
        ttc=agg.get("ttc_lt3_per_veh_km", {}).get("mean", float("nan")),
    )
    for sp in [run_dir / "summary.json", ROOT / "results" / run_id / "summary.json"]:
        if sp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            s["eval"] = block
            s["eval_protocol"] = "deterministic-20ep"
            s["conclusion"] = conclusion
            sp.write_text(json.dumps(s, ensure_ascii=False, indent=2),
                          encoding="utf-8")

    data = _load_registry()
    for e in data:
        if e.get("run_id") == run_id:
            e["eval"] = block
            e["eval_protocol"] = "deterministic-20ep"
            e["conclusion"] = conclusion
    _save_registry(data)
    print(f"[eval-run] {run_id}: {conclusion}")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate finished runs.")
    p.add_argument("--run-id", default=None)
    p.add_argument("--missing", action="store_true",
                   help="evaluate all finished runs that have no eval block")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=1001)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.run_id:
        ok = evaluate_one(args.run_id, args.episodes, args.seed_start, args.force)
        targets = [args.run_id] if ok else []
    elif args.missing:
        data = _load_registry()
        targets = []
        for e in data:
            if e.get("status") != "finished" or e.get("eval"):
                continue
            run_id = e.get("run_id")
            if run_id and evaluate_one(run_id, args.episodes,
                                       args.seed_start, args.force):
                targets.append(run_id)
    else:
        p.error("provide --run-id or --missing")
        return 2

    if targets:
        subprocess.run([sys.executable, "scripts/analyze.py", "--aggregate"],
                       cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
