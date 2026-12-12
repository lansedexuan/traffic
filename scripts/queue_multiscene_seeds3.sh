#!/usr/bin/env bash
# Training-seed 3 replication for ENV-1/ENV-3 delay-fill.
# Same config as T31/T32, PPO seed 3; each training followed by its own
# predictor + D0/D20/D100 eval.
#
# Usage: scripts/queue_multiscene_seeds3.sh [wait_pid]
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
  echo "[multiseed3] waiting for pid ${WAIT_PID} $(date '+%F %T')"
  wait_pid "${WAIT_PID}"
fi

run_scene() {
  local scenario="$1" tag="$2" n_actions="$3" seed="$4"
  echo "[multiseed3] start ${scenario} tag=${tag} seed=${seed} $(date '+%F %T')"
  BATCH_SIZE=64 VF_COEF=0.5 PROGRESS_WINDOW=0 \
    scripts/launch_tdl_full.sh "${scenario}" etrans 1000000 3 "${seed}" "${tag}" 2048
  wait_pid "$(cat "artifacts/tscdl/${tag}.pid")"
  echo "[multiseed3] training done ${scenario}/${tag} $(date '+%F %T')"
  scripts/run_scene_delay_pipeline.sh "${scenario}" "${tag}" "${n_actions}"
  echo "[multiseed3] pipeline done ${scenario}/${tag} $(date '+%F %T')"
}

run_scene train_three_3 tdl_env1_three_1m_s3 3 3
run_scene train_six_345 tdl_env3_six_1m_s3 6 3
echo "[multiseed3] ALL DONE $(date '+%F %T')"
