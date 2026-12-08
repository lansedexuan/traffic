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
from collections import deque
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


def _find_newest_progress(start_ts: float,
                          ray_name: str | None = None) -> Path | None:
    root = Path.home() / "ray_results"
    if ray_name:
        scoped = root / str(ray_name)
        if scoped.exists():
            root = scoped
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


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.read_bytes())
        return h.hexdigest()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _archive_checkpoint(progress: Path, run_dir: Path) -> dict | None:
    """Copy the final Ray checkpoint into a stable run directory."""
    trial = progress.parent
    cks = []
    for p in trial.glob("checkpoint_*"):
        try:
            idx = int(p.name.split("_")[-1])
        except ValueError:
            continue
        cks.append((idx, p))
    if not cks:
        return None
    src = max(cks, key=lambda x: x[0])[1]
    dest = run_dir / "checkpoint"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    try:
        rel_path = str(dest.relative_to(ROOT))
    except ValueError:
        rel_path = str(dest)
    return {
        "path": rel_path,
        "source": str(src),
        "sha256": _sha256_path(dest),
    }


def _read_progress_tail(path: Path, tail_n: int = 5):
    """Read the last N valid rows without loading the whole 40MB CSV.

    Ray's progress.csv can contain fields >128KB (the default csv limit) and
    may end with a partially-written line. We raise the field limit and keep
    only rows with a non-empty ``training_iteration``.
    """
    csv.field_size_limit(10 ** 8)
    tail = deque(maxlen=tail_n)
    header = []
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            header = list(reader.fieldnames or [])
            for row in reader:
                if row.get("training_iteration"):
                    tail.append(row)
    except Exception as exc:
        print(f"[runner][WARN] progress.csv parse failed: {exc}")
        return {}, [], header
    return (tail[-1] if tail else {}), list(tail), header


def _pick_metrics(row: dict) -> dict:
    aliases = {
        "training_iteration": ["training_iteration"],
        "episode_reward_mean": [
            "episode_reward_mean", "sampler_results/episode_reward_mean"
        ],
        "episode_reward_min": [
            "episode_reward_min", "sampler_results/episode_reward_min"
        ],
        "episode_reward_max": [
            "episode_reward_max", "sampler_results/episode_reward_max"
        ],
        "episode_len_mean": [
            "episode_len_mean", "sampler_results/episode_len_mean"
        ],
        "timesteps_total": [
            "timesteps_total", "num_env_steps_sampled",
            "info/num_env_steps_sampled",
        ],
        "time_total_s": ["time_total_s"],
    }
    out = {}
    for key, candidates in aliases.items():
        value = None
        for name in candidates:
            if row.get(name) not in (None, "", "nan"):
                value = row[name]
                break
        if value is None:
            out[key] = None
            continue
        try:
            out[key] = float(value) if "." in str(value) else int(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


def _write_progress_tail(path: Path, rows: list, header: list) -> None:
    """Write a small CSV with selected columns for later inspection."""
    if not rows:
        return
    preferred = [
        "training_iteration",
        "episode_reward_mean",
        "episode_reward_min",
        "episode_reward_max",
        "episode_len_mean",
        "timesteps_total",
        "num_env_steps_sampled",
        "time_total_s",
        "sampler_results/episode_reward_mean",
    ]
    cols = [c for c in preferred if c in header] or header
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _append_registry(entry: dict) -> None:
    """Insert or replace a registry entry keyed by run_id (atomic write)."""
    path = ROOT / "experiments" / "registry.yaml"
    data = []
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                data = loaded
        except Exception:
            data = []
    run_id = entry.get("run_id")
    data = [e for e in data if e.get("run_id") != run_id]
    data.append(entry)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _sanitize(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "-" for c in s)[:48]


def _unique_run_id(base: str, run_root: Path) -> str:
    candidate = base
    i = 2
    while (run_root / candidate).exists():
        candidate = f"{base}-r{i}"
        i += 1
    return candidate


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
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_run_id = f"{exp_id}__{scenario}__{method}__h{h_used}__s{seed}__{ts}"
    run_root = ROOT / "artifacts" / "runs"
    run_id = _unique_run_id(base_run_id, run_root)
    run_dir = run_root / run_id

    env = os.environ.copy()
    # Keep BLAS/OpenMP single-threaded per worker: 15 Ray workers + PyCharm on
    # a 16-core box otherwise oversubscribe and thrash.
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(_k, "1")
    for k, v in (cfg.get("env_vars", {}) or {}).items():
        env[str(k)] = str(v)
    # Optional "workers: N" in YAML: leave cores for PyCharm/OS.
    workers = cfg.get("workers")
    if workers is not None:
        env["N_CPUS"] = str(int(workers))
        env["N_ROLLOUTS"] = str(int(workers))
    env["PYTHONHASHSEED"] = str(seed)
    env["SEED"] = str(seed)
    env["SUMO_SEED"] = str(seed * 1000)
    # Unique Ray experiment directory so sequential runs cannot inherit the
    # previous seed's progress.csv/checkpoint.
    env["RAY_EXPERIMENT_NAME"] = run_id
    # The RL block used to be decorative; pass gamma through so PBRS and PPO
    # cannot silently use different discounts.
    rl_cfg = cfg.get("rl", {}) or {}
    env["RL_GAMMA"] = str(float(rl_cfg.get("gamma", 0.999)))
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
    git_start = _git_info()
    _write_json(run_dir / "git.json", git_start)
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
    checkpoint_info = None
    progress = _find_newest_progress(start_ts, ray_name=run_id)
    if progress is not None:
        ray_dir = run_dir / "ray"
        ray_dir.mkdir(parents=True, exist_ok=True)
        # Do NOT copy the full progress.csv (can be 40MB+) or result.json.
        # Keep a 5-row tail with selected columns + the last row as JSON.
        last_row, tail_rows, header = _read_progress_tail(progress)
        _write_progress_tail(ray_dir / "progress_tail.csv", tail_rows, header)
        metrics = _pick_metrics(last_row)
        _write_json(ray_dir / "last_row.json", metrics)
        params = progress.parent / "params.json"
        if params.exists():
            shutil.copy2(params, ray_dir / "params.json")
        metrics["progress_source"] = str(progress)
        try:
            checkpoint_info = _archive_checkpoint(progress, run_dir)
        except Exception as exc:
            print(f"[runner][WARN] checkpoint archive failed: {exc}")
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
        "smoke": bool(int(num_steps) <= 1),
        "config": str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path),
        "config_sha256": config_hash,
        "git": git_start,
        "started": started_iso,
        "finished": finished_iso,
        "duration_min": duration_min,
        "metrics": metrics,
        "checkpoint": checkpoint_info,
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
        "smoke": bool(int(num_steps) <= 1),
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
        "checkpoint": checkpoint_info,
        "eval_protocol": "pending-independent-eval",
        "conclusion": "",
        "tags": [method, scenario],
    }
    _append_registry(registry_entry)

    print(f"[done] status={status} duration={duration_min}min")
    print(f"       summary : {run_dir / 'summary.json'}")
    print(f"       registry: experiments/registry.yaml")
    if status == "finished_no_ray":
        print("[runner][WARN] no Ray progress/checkpoint found; treating as failure")
    return 0 if status == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
