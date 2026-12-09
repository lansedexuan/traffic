#!/usr/bin/env python
"""Live progress bars for every CoTVTS experiment.

Reads the atomic status files written by ``cotvts.utils.progress`` (RL,
dataset collection, predictor training, evaluation) and falls back to parsing
``artifacts/runs/*/train.log`` for old RL runs.  Auto-detects the newest
active experiment, so one open window follows whatever is currently running.

Usage:
  python scripts/progress.py                 # one snapshot
  python scripts/progress.py --watch         # refresh every 2 s
  python scripts/progress.py --watch --interval 1
  python scripts/progress.py --run-id E24    # filter
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cotvts.utils.progress import progress_dir  # noqa: E402

RUNS = ROOT / "artifacts" / "runs"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ROW_RE = re.compile(
    r"^\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*(-?[\d.]+)\s*\|\s*(-?[\d.]+)\s*"
    r"\|\s*(-?[\d.]+)\s*\|\s*([\d.]+)"
)


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"


def _bar(done: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "?" * width + "]"
    frac = min(1.0, max(0.0, done / total))
    filled = int(round(frac * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _parse_train_log(path: Path) -> list[dict]:
    rows: dict[int, dict] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    for raw in text.splitlines():
        m = ROW_RE.match(ANSI_RE.sub("", raw))
        if not m:
            continue
        it = int(m.group(1))
        rows[it] = {
            "iteration": it,
            "elapsed_min": float(m.group(2)),
            "reward_mean": float(m.group(3)),
            "ep_len_mean": float(m.group(6)),
        }
    return [rows[k] for k in sorted(rows)]


def _status_entries(stale_s: float) -> list[dict]:
    entries = []
    d = progress_dir()
    if not d.exists():
        return entries
    for p in d.glob("*.json"):
        try:
            st = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        age = time.time() - float(st.get("updated_ts") or p.stat().st_mtime)
        st["_source"] = "status"
        st["_age"] = age
        if st.get("status") == "running":
            if age <= stale_s:
                entries.append(st)
        elif age <= 60:
            entries.append(st)
    return entries


def _rl_fallback(stale_s: float) -> list[dict]:
    """Old RL runs have no status JSON; parse their train.log instead."""
    if not RUNS.exists():
        return []
    known = set()
    d = progress_dir()
    if d.exists():
        for p in d.glob("*.json"):
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if st.get("kind") == "rl":
                # Status JSONs from the RL callback may carry key=None; the
                # run directory name is in ``name`` and must also suppress the
                # legacy train.log row (otherwise every run appears twice).
                if st.get("key") is not None:
                    known.add(str(st.get("key")))
                if st.get("name") is not None:
                    known.add(str(st.get("name")))
    entries = []
    for run_dir in RUNS.iterdir():
        log = run_dir / "train.log"
        if not log.exists() or run_dir.name in known:
            continue
        try:
            age = time.time() - log.stat().st_mtime
        except OSError:
            continue
        summary_path = run_dir / "summary.json"
        finished = False
        if summary_path.exists():
            try:
                finished = json.loads(
                    summary_path.read_text(encoding="utf-8")
                ).get("status") == "finished"
            except Exception:
                pass
        if age > stale_s and not (finished and age <= 60):
            continue
        rows = _parse_train_log(log)
        if not rows:
            continue
        cfg = _load_yaml(run_dir / "config.yaml")
        total = int(cfg.get("num_steps") or 0)
        last = rows[-1]
        elapsed = float(last.get("elapsed_min") or 0) * 60.0
        entries.append({
            "name": run_dir.name,
            "kind": "rl",
            "done": int(last["iteration"]),
            "total": total,
            "unit": "iter",
            "status": "finished" if finished else "running",
            "elapsed_s": elapsed,
            "updated_ts": time.time() - age,
            "metrics": {
                "episode_reward_mean": last.get("reward_mean"),
                "ep_len_mean": last.get("ep_len_mean"),
            },
            "_source": "train.log",
            "_age": age,
        })
    return entries


def collect(stale_s: float) -> list[dict]:
    entries = _status_entries(stale_s)
    seen = {
        (e.get("kind"), str(e.get("key")))
        for e in entries
    }
    for e in _rl_fallback(stale_s):
        if ("rl", str(e.get("name"))) not in seen:
            entries.append(e)
    entries.sort(
        key=lambda e: (e.get("status") != "running",
                       -float(e.get("updated_ts") or 0))
    )
    return entries


def _metric_text(entry: dict) -> str:
    kind = entry.get("kind")
    m = entry.get("metrics") or {}
    keys = {
        "rl": ("episode_reward_mean", "ep_len_mean"),
        "collect": ("episode", "windows"),
        "cf": ("episode", "pairs"),
        "predict": ("val_mae", "epoch"),
        "eval": ("att", "completion"),
    }.get(kind, ())
    parts = []
    for k in keys:
        if k in m and m[k] is not None:
            v = m[k]
            if isinstance(v, float):
                parts.append(f"{k}={v:.3f}")
            else:
                parts.append(f"{k}={v}")
    if not parts:
        for k, v in list(m.items())[:2]:
            if isinstance(v, (int, float)):
                parts.append(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}")
    return "  ".join(parts)


def render(entries: list[dict], width: int = 40) -> str:
    if not entries:
        return ("waiting for an active experiment...\n"
                "start one with scripts/launch_training.sh or any collector; "
                "this window will pick it up automatically.")
    lines = []
    now = time.time()
    for e in entries:
        done = int(e.get("done") or 0)
        total = int(e.get("total") or 0)
        pct = (100.0 * done / total) if total > 0 else float("nan")
        elapsed = float(e.get("elapsed_s") or 0)
        eta = ""
        if e.get("status") == "running" and done > 0 and total > done:
            eta = "ETA " + _fmt_duration(elapsed * (total - done) / done)
        elif e.get("status") != "running":
            eta = e.get("status", "")
        name = str(e.get("name") or "?")
        if len(name) > width:
            name = name[: width - 3] + "..."
        pct_s = f"{pct:5.1f}%" if total > 0 else "  ?  "
        line = (f"{name:<{width}}  {str(e.get('kind','run')):<7s} "
                f"{_bar(done, total)} {done:>4d}/{total:<4d} {pct_s} "
                f"{eta:<10s} {_metric_text(e)}")
        lines.append(line.rstrip())
    lines.append("")
    lines.append(f"updated {time.strftime('%H:%M:%S')}  "
                 f"({len(entries)} experiment(s))")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Live experiment progress bars.")
    p.add_argument("--watch", action="store_true", help="refresh continuously")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--once", action="store_true", help="print once (default)")
    p.add_argument("--run-id", default=None, help="filter by run_id substring")
    p.add_argument("--stale", type=float, default=300.0,
                   help="seconds after which a silent run is considered stale")
    p.add_argument("--no-clear", action="store_true")
    args = p.parse_args()

    def snapshot() -> str:
        entries = collect(args.stale)
        if args.run_id:
            entries = [e for e in entries
                       if args.run_id in str(e.get("name", ""))
                       or args.run_id in str(e.get("key", ""))]
        return render(entries)

    if not args.watch:
        print(snapshot())
        return 0
    try:
        while True:
            if not args.no_clear:
                print("\033[2J\033[H", end="")
            print(snapshot())
            print("\nCtrl-C to quit.", flush=True)
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
