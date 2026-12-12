#!/usr/bin/env bash
# Delay-aware (D20-trained) baselines for ENV-1/ENV-3.
# Same 1e6/3-env budget as the D0-trained policies, but training also sees the
# 20 s observation delay; evaluated at D20 without any fill.  This gives the
# conservative "delay-aware training" reference for the fill comparison.
#
# Usage: scripts/queue_delayaware_baselines.sh [wait_pid]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WAIT_PID="${1:-}"
PY="${PY:-/home/dk/anaconda3/envs/phase0_tscdl/bin/python}"
cd "${ROOT}"
mkdir -p artifacts/tscdl

wait_pid() {
  local pid="$1"
  while kill -0 "${pid}" 2>/dev/null; do sleep 30; done
}

if [ -n "${WAIT_PID}" ]; then
  echo "[delayaware] waiting for pid ${WAIT_PID} $(date '+%F %T')"
  wait_pid "${WAIT_PID}"
fi

export SUMO_HOME="/usr/share/sumo"
export PYTHONPATH="${ROOT}/src:/usr/share/sumo/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

eval_d20() {
  local scenario="$1" tag="$2"
  local model="artifacts/tscdl/${tag}/model/final_model.zip"
  local vec="artifacts/tscdl/${tag}/model/vec_normalize.pkl"
  for S in 1001 1002 1003; do
    for R in 0 1 2 3 4; do
      (
        timeout 900 "${PY}" src/tsc_thesis/baselines/tsc_delaylight/eval_full.py \
          --scenario "${scenario}" --model "${model}" --vecnorm "${vec}" \
          --model_name etrans --refine 0 --statistic 1 \
          --delay 4 --route "${R}.rou.xml" --num_seconds 4000 --episodes 1 \
          --seed_start "${S}" --tag "s${S}_${tag}_d20_r${R}" \
          > "/tmp/${tag}_d20_${S}_${R}.log" 2>&1
      ) &
    done
    wait
  done
  echo "[delayaware] eval done ${tag} $(date '+%F %T')"
}

run_scene() {
  local scenario="$1" tag="$2"
  echo "[delayaware] start ${scenario}/${tag} $(date '+%F %T')"
  DELAY=4 BATCH_SIZE=64 VF_COEF=0.5 PROGRESS_WINDOW=0 \
    scripts/launch_tdl_full.sh "${scenario}" etrans 1000000 3 1 "${tag}" 2048
  wait_pid "$(cat "artifacts/tscdl/${tag}.pid")"
  echo "[delayaware] training done ${tag} $(date '+%F %T')"
  eval_d20 "${scenario}" "${tag}"
}

run_scene train_three_3 tdl_env1_three_d20_1m
run_scene train_six_345 tdl_env3_six_d20_1m
echo "[delayaware] ALL DONE $(date '+%F %T')"
