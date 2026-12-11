#!/usr/bin/env bash
# Queue T11-style baseline training for extra training seeds, one at a time.
#
# Usage: scripts/queue_e1_seeds.sh [wait_pid]
#
# The optional wait_pid lets the queue start after the currently running
# training exits (e.g. T19). Each training uses the same config as T11
# (3 envs, n_steps=2048, batch=64, vf_coef=0.5, 1e6 steps) but a different
# PPO seed. The launcher starts its own guard and detached training process;
# this script waits for each pidfile to exit before starting the next run.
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
  echo "[queue] waiting for pid ${WAIT_PID} $(date '+%F %T')"
  wait_pid "${WAIT_PID}"
fi

run_seed() {
  local seed="$1" tag="$2"
  echo "[queue] start seed ${seed} tag ${tag} $(date '+%F %T')"
  BATCH_SIZE=64 VF_COEF=0.5 PROGRESS_WINDOW=0 \
    scripts/launch_tdl_full.sh train_four_345 etrans 1000000 3 "${seed}" "${tag}" 2048
  wait_pid "$(cat "artifacts/tscdl/${tag}.pid")"
  echo "[queue] finished seed ${seed} tag ${tag} $(date '+%F %T')"
  # Build this seed's own action-conditioned predictor and evaluate delay-fill.
  scripts/run_seed_fill_pipeline.sh "${seed}" "${tag}"
  echo "[queue] pipeline finished seed ${seed} $(date '+%F %T')"
}

run_seed 2 tdl_e1_codehp_1m_s2
run_seed 3 tdl_e1_codehp_1m_s3
echo "[queue] ALL DONE $(date '+%F %T')"
