#!/usr/bin/env bash
# Launch one or more CoTV training runs detached from the Claude/IDE session.
#
# Usage:
#   scripts/launch_training.sh configs/experiments/E00_cotv_1x6.yaml 42 43 44
#
# The run itself writes artifacts/runs/<run_id>/train.log; this launcher adds a
# console log under artifacts/launcher/ for tail -f. Attach a new terminal
# window (PyCharm Terminal or system terminal) and monitor with:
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

mkdir -p artifacts/launcher
TS="$(date +%Y%m%d-%H%M%S)"
for SEED in "$@"; do
  LOG="artifacts/launcher/$(basename "$CONFIG" .yaml)_s${SEED}_${TS}.log"
  echo "launching $CONFIG seed=$SEED -> $LOG"
  nohup python scripts/run_experiment.py --config "$CONFIG" --seed "$SEED" \
    > "$LOG" 2>&1 &
  echo "  pid=$!  log=$LOG"
done

echo
echo "Monitor in a NEW terminal window (not this Claude session):"
echo "  cd $ROOT"
echo "  python scripts/plot_training.py --list"
echo "  python scripts/plot_training.py --run-id <latest_run_id> --watch --interval 15"
echo "  tail -f artifacts/launcher/*.log"
