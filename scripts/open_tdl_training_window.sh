#!/usr/bin/env bash
# Open a dedicated terminal window for one TSC-DelayLight full-baseline run.
# The window stays open after the run so it can be reused for eval/monitoring.
#
# Usage:
#   scripts/open_tdl_training_window.sh [scenario] [model] [steps] [envs] [seed] [tag]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="${1:-train_four_345}"
MODEL="${2:-etrans}"
STEPS="${3:-100000}"
ENVS="${4:-3}"
SEED="${5:-1}"
TAG="${6:-tdl_full_train_${SCENARIO}_${MODEL}_${STEPS}}"

CMD="cd '$ROOT' && ./scripts/launch_tdl_full.sh '$SCENARIO' '$MODEL' '$STEPS' '$ENVS' '$SEED' '$TAG'; rc=\$?; echo; echo \"[TDL] exit \$rc; window kept open for reuse\"; exec bash"

for term in /usr/bin/gnome-terminal /usr/bin/konsole \
            /usr/bin/xfce4-terminal /usr/bin/x-terminal-emulator /usr/bin/xterm; do
  [ -x "$term" ] || continue
  case "$term" in
    *gnome-terminal*)
      exec "$term" --title="TDL training: $TAG" -- bash -lc "$CMD" ;;
    *konsole*|*xterm*)
      exec "$term" -e bash -lc "$CMD" ;;
    *xfce4-terminal*)
      exec "$term" -x bash -lc "$CMD" ;;
    *x-terminal-emulator*)
      exec "$term" -e bash -lc "$CMD" ;;
  esac
done

echo "[TDL] no terminal emulator found; run:"
echo "  cd $ROOT && ./scripts/launch_tdl_full.sh $SCENARIO $MODEL $STEPS $ENVS $SEED $TAG"
