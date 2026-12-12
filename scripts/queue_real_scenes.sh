#!/usr/bin/env bash
# Real-scene D0 training + delay-fill pipeline for cologne1 / ingolstadt1.
# One training at a time; each is followed by its own predictor + D0/D20/D100 eval.
#
# Usage: scripts/queue_real_scenes.sh [wait_pid]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WAIT_PID="${1:-}"
cd "${ROOT}"
mkdir -p artifacts/tscdl

wait_pid() {
  local pid="$1"
  while kill -0 "${pid}" 2>/dev/null; do sleep 30; done
}

if [ -n "${WAIT_PID}" ]; then
  echo "[realscene] waiting for pid ${WAIT_PID} $(date '+%F %T')"
  wait_pid "${WAIT_PID}"
fi

run_scene() {
  local scenario="$1" tag="$2" route="$3" n_actions="$4"
  echo "[realscene] start ${scenario}/${tag} $(date '+%F %T')"
  BATCH_SIZE=64 VF_COEF=0.5 PROGRESS_WINDOW=0 \
    scripts/launch_tdl_full.sh "${scenario}" etrans 1000000 3 1 "${tag}" 2048
  wait_pid "$(cat "artifacts/tscdl/${tag}.pid")"
  echo "[realscene] training done ${tag} $(date '+%F %T')"
  scripts/run_real_scene_pipeline.sh "${scenario}" "${tag}" "${route}" "${n_actions}"
  echo "[realscene] pipeline done ${tag} $(date '+%F %T')"
}

run_scene cologne1 tdl_cologne1_d0_1m cologne1.rou.xml 4
run_scene ingolstadt1 tdl_ingolstadt1_d0_1m ingolstadt1.rou.xml 3
echo "[realscene] ALL DONE $(date '+%F %T')"
