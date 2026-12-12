#!/usr/bin/env bash
# Train + delay-fill pipeline for the paper's other TSC-DelayLight scenarios:
#   ENV-1 = train_three_3 (3-phase)
#   ENV-3 = train_six_345  (6-phase; 6phases.net.xml)
# One training at a time; each is followed by its own predictor + D20/D100 eval.
#
# Usage: scripts/queue_multiscene.sh [wait_pid]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WAIT_PID="${1:-}"
cd "${ROOT}"
mkdir -p artifacts/tscdl

wait_pid() {
  local pid="$1"
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 30
  done
}

if [ -n "${WAIT_PID}" ]; then
  echo "[multiscene] waiting for pid ${WAIT_PID} $(date '+%F %T')"
  wait_pid "${WAIT_PID}"
fi

run_scene() {
  local scenario="$1" tag="$2" n_actions="$3"
  echo "[multiscene] start ${scenario} tag=${tag} n_actions=${n_actions} $(date '+%F %T')"
  BATCH_SIZE=64 VF_COEF=0.5 PROGRESS_WINDOW=0 \
    scripts/launch_tdl_full.sh "${scenario}" etrans 1000000 3 1 "${tag}" 2048
  wait_pid "$(cat "artifacts/tscdl/${tag}.pid")"
  echo "[multiscene] training done ${scenario} $(date '+%F %T')"
  scripts/run_scene_delay_pipeline.sh "${scenario}" "${tag}" "${n_actions}"
  echo "[multiscene] pipeline done ${scenario} $(date '+%F %T')"
}

run_scene train_three_3 tdl_env1_three_1m 3
run_scene train_six_345 tdl_env3_six_1m 6
echo "[multiscene] ALL DONE $(date '+%F %T')"
