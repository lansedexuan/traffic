#!/usr/bin/env bash
# Launch one or more CoTV training runs **sequentially**, detached from the
# Claude/IDE session. Never runs seeds in parallel (each seed already uses
# 13-15 SUMO workers).
#
# Usage:
#   scripts/launch_training.sh configs/experiments/E00_cotv_1x6.yaml 42 43 44
#
# The run itself writes artifacts/runs/<run_id>/train.log; this launcher adds a
# batch console log under artifacts/launcher/. Monitor in a NEW terminal:
#   python scripts/plot_training.py --list
#   python scripts/plot_training.py --run-id <run_id> --watch --interval 15
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <config.yaml> <seed> [seed ...]"
  exit 1
fi

CONFIG="$1"
shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Read-only disk check: warn, never auto-clean. Cleanup requires a human to
# review a scan manifest and run apply/purge manually (docs/16).
python scripts/disk_guard.py --path "$ROOT" || {
  echo "WARNING: low disk. Training will continue; cleanup is NOT automatic."
}

mkdir -p artifacts/launcher
TS="$(date +%Y%m%d-%H%M%S)"
LOG="artifacts/launcher/$(basename "$CONFIG" .yaml)_batch_${TS}.log"

# Sequential loop inside one detached process. Seed N+1 starts only after seed
# N exits; a failure stops the batch so it can be diagnosed instead of silently
# producing fewer seeds.
nohup bash -c '
  CONFIG="$1"; shift
  for SEED in "$@"; do
    echo "=== $(date "+%F %T") seed ${SEED} start ==="
    python scripts/run_experiment.py --config "$CONFIG" --seed "$SEED"
    RC=$?
    echo "=== $(date "+%F %T") seed ${SEED} exit ${RC} ==="
    if [ "$RC" -ne 0 ]; then
      echo "batch stopped at seed ${SEED} (rc=${RC})"
      exit "$RC"
    fi
  done
  echo "=== $(date "+%F %T") batch complete ==="
' _ "$CONFIG" "$@" > "$LOG" 2>&1 &

echo "launched batch pid=$!  log=$LOG"

# One progress window per batch; scripts/progress.py follows the newest active
# experiment automatically (RL, collector, predictor, eval). Opt out with
# PROGRESS_WINDOW=0.
if [ "${PROGRESS_WINDOW:-1}" != "0" ]; then
  setsid "$ROOT/scripts/open_progress_window.sh" >/dev/null 2>&1 &
fi

echo
echo "Progress: a window should open with scripts/progress.py --watch."
echo "If it did not open, run in a new terminal:"
echo "  cd $ROOT"
echo "  python scripts/progress.py --watch"
echo "Plots and logs:"
echo "  python scripts/plot_training.py --list"
echo "  python scripts/plot_training.py --run-id <latest_run_id> --watch --interval 15"
echo "  tail -f $LOG"
