#!/usr/bin/env python
"""P0 experiment runner (compatible with flow/examples/train_ppo1.py).

What it does:
  1. reads a YAML experiment config
  2. creates artifacts/runs/<run_id>/ and snapshots git/config/env/seeds
  3. maps config.env_vars to environment variables and launches train_ppo1.py
  4. collects the newest Ray progress.csv / result.json
  5. writes results/<run_id>/summary.json and appends experiments/registry.yaml

Usage:
  python scripts/run_experiment.py --config configs/experiments/E03.yaml --seed 42 --dry-run
  python scripts/run_experiment.py --config configs/experiments/E03.yaml --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd, cwd=ROOT):
    try:
        return subprocess.check_output(
            cmd, cwd=str(cwd), stderr=subprocess.DEVNULL
        ).decode("utf-8", "replace").strip()
    except Exception:
        return ""


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict:
    sha = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    porcelain = _run(["git", "status", "--porcelain"])
    diff = _run(["git", "diff", "HEAD"]) if porcelain else ""
    return {
        "sha": sha,
        "branch": branch,
        "dirty": bool(porcelain),
        "status": porcelain.splitlines() if porcelain else [],
        "diff": diff[:200000],
    }


def _host_info() -> dict:
    gpu = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
         "--format=csv,noheader"]
    )
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "gpu": gpu,
        "cpu_count": os.cpu_count(),
    }


def _seed_info(seed: int) -> dict:
    info = {"seed": seed, "pythonhashseed": os.environ.get("PYTHONHASHSEED")}
    for mod in ("numpy", "torch", "ray"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            info[mod] = "not-installed"
    sumo = _run(["sumo", "--version"])
    info["sumo"] = sumo.splitlines()[0] if sumo else "not-found"
    return info


def _find_newest_progress(start_ts: float) -> Path | None:
    root = Path.home() / "ray_results"
    if not root.exists():
        return None
    candidates = []
    for p in root.rglob("progress.csv"):
        try:
            if p.stat().st_mtime >= start_ts - 60:
                candidates.append(p)
        except OSError:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _read_last_progress_row(path: Path) -> dict:
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return {}
    return rows[-1] if rows else {}


def _pick_metrics(row: dict) -> dict:
    keys = [
        "training_iteration",
        "episode_reward_mean",
        "episode_reward_min",
        "episode_reward_max",
        "episode_len_mean",
        "timesteps_total",
        "time_total_s",
    ]
    out = {}
    for k in keys:
        if k not in row:
            out[k] = None
            continue
        try:
            out[k] = float(row[k]) if "." in str(row[k]) else int(row[k])
        except (TypeError, ValueError):
            out[k] = row[k]
    return out


def _append_registry(entry: dict) -> None:
    path = ROOT / "experiments" / "registry.yaml"
    data = []
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                data = loaded
        except Exception:
            data = []
    data.append(entry)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _sanitize(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "-" for c in s)[:48]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one experiment with full snapshots.")
    parser.add_argument("--config", required=True, help="configs/experiments/<id>.yaml")
    parser.add_argument("--seed", type=int, default=None, help="seed (default: first in config)")
    parser.add_argument("--num-steps", type=int, default=None, help="override num_steps")
    parser.add_argument("--dry-run", action="store_true", help="print plan only")
    args = parser.parse_args()

    cfg_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    if not cfg_path.exists():
        print(f"[ERROR] config not found: {cfg_path}")
        return 2
    raw = cfg_path.read_bytes()
    cfg = yaml.safe_load(raw) or {}

    exp_id = str(cfg.get("id", "EXX"))
    scenario = str(cfg.get("scenario", "CoTV_grid"))
    ray_name = str(cfg.get("ray_name", scenario))
    seeds = cfg.get("seeds", [42])
    seed = args.seed if args.seed is not None else int(seeds[0])
    if args.seed is not None and args.seed not in seeds:
        print(f"[WARN] seed {seed} not in config seeds {seeds}")
    num_steps = int(args.num_steps if args.num_steps is not None else cfg.get("num_steps", 150))

    model_cfg = cfg.get("model", {}) or {}
    method = _sanitize(str(model_cfg.get("integration", "base")))
    h_used = str((cfg.get("env_vars", {}) or {}).get("ITS_H_USED", "na"))
    ts = datetime.now().strftime("%Y%m%d-%H%M")
    run_id = f"{exp_id}__{scenario}__{method}__h{h_used}__s{seed}__{ts}"
    run_dir = ROOT / "artifacts" / "runs" / run_id

    env = os.environ.copy()
    for k, v in (cfg.get("env_vars", {}) or {}).items():
        env[str(k)] = str(v)
    env["PYTHONHASHSEED"] = str(seed)
    env["SEED"] = str(seed)
    env["SUMO_SEED"] = str(seed * 1000)
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

    cmd = [
        sys.executable,
        "flow/examples/train_ppo1.py",
        scenario,
        "--num_steps",
        str(num_steps),
    ]

    print("=" * 78)
    print(f"run_id   : {run_id}")
    print(f"config   : {cfg_path.relative_to(ROOT) if cfg_path.is_relative_to(ROOT) else cfg_path}")
    print(f"scenario : {scenario} (ray_name={ray_name})")
    print(f"seed     : {seed}")
    print(f"steps    : {num_steps}")
    print(f"command  : {' '.join(cmd)}")
    print(f"run_dir  : {run_dir}")
    print("env      : " + ", ".join(f"{k}={env[k]}" for k in sorted((cfg.get('env_vars') or {}))))
    print("=" * 78)

    if args.dry_run:
        print("[dry-run] no files written, no training started.")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, run_dir / "config.yaml")
    (run_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    _write_json(run_dir / "git.json", _git_info())
    _write_json(run_dir / "seed.json", _seed_info(seed))
    _write_json(run_dir / "host.json", _host_info())
    (run_dir / "pip_freeze.txt").write_text(
        _run([sys.executable, "-m", "pip", "freeze"]) + "\n", encoding="utf-8"
    )
    config_hash = _sha256_bytes(raw)

    start_ts = time.time()
    started_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    status = "finished"
    returncode = None
    log_path = run_dir / "train.log"
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        returncode = proc.returncode
        if returncode != 0:
            status = "failed"
    except KeyboardInterrupt:
        status = "aborted"
        print("\n[WARN] interrupted by user")
    except Exception as exc:  # pragma: no cover
        status = "failed"
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n[runner exception] {exc}\n")

    finished_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    duration_min = round((time.time() - start_ts) / 60.0, 2)

    metrics = {}
    progress = _find_newest_progress(start_ts)
    if progress is not None:
        ray_dir = run_dir / "ray"
        ray_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(progress, ray_dir / "progress.csv")
        for name in ("result.json", "params.json"):
            sibling = progress.parent / name
            if sibling.exists():
                shutil.copy2(sibling, ray_dir / name)
        metrics = _pick_metrics(_read_last_progress_row(progress))
        metrics["progress_source"] = str(progress)
    else:
        if status == "finished":
            status = "finished_no_ray"

    summary = {
        "run_id": run_id,
        "exp_id": exp_id,
        "status": status,
        "returncode": returncode,
        "scenario": scenario,
        "ray_name": ray_name,
        "seed": seed,
        "num_steps": num_steps,
        "config": str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path),
        "config_sha256": config_hash,
        "git": _git_info(),
        "started": started_iso,
        "finished": finished_iso,
        "duration_min": duration_min,
        "metrics": metrics,
        "artifacts": str(run_dir.relative_to(ROOT)),
        "notes": cfg.get("notes", ""),
    }
    _write_json(run_dir / "summary.json", summary)
    results_dir = ROOT / "results" / run_id
    _write_json(results_dir / "summary.json", summary)

    registry_entry = {
        "run_id": run_id,
        "exp_id": exp_id,
        "status": status,
        "hypothesis": cfg.get("hypothesis", ""),
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "git_sha": summary["git"]["sha"],
        "git_branch": summary["git"]["branch"],
        "dirty": summary["git"]["dirty"],
        "config": summary["config"],
        "config_hash": config_hash,
        "started": started_iso,
        "finished": finished_iso,
        "duration_min": duration_min,
        "artifacts": summary["artifacts"],
        "metrics": metrics,
        "eval_protocol": "pending-independent-eval",
        "conclusion": "",
        "tags": [method, scenario],
    }
    _append_registry(registry_entry)

    print(f"[done] status={status} duration={duration_min}min")
    print(f"       summary : {run_dir / 'summary.json'}")
    print(f"       registry: experiments/registry.yaml")
    return 0 if status in ("finished", "finished_no_ray") else 1


if __name__ == "__main__":
    raise SystemExit(main())
