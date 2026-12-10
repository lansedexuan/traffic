#!/usr/bin/env bash
# Launch the full TSC-DelayLight baseline (tshub choose_next_phase) in a terminal.
# Usage: scripts/launch_tdl_full.sh [scenario] [model] [steps] [envs] [seed] [tag] [n_steps]
# Example (paper-aligned E1: ETrans encoder, 1e6 steps, 3 envs, seed 1):
#   scripts/launch_tdl_full.sh train_four_345 etrans 1000000 3 1 \
#     tdl_full_train_four_345_etrans_1m
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="${1:-train_four_345}"
MODEL="${2:-etrans}"
STEPS="${3:-1000000}"
ENVS="${4:-3}"
SEED="${5:-1}"
TAG="${6:-tdl_full_${SCENARIO}_${MODEL}_${STEPS}}"
N_STEPS="${7:-2048}"
PYTHON="/home/dk/anaconda3/envs/phase0_tscdl/bin/python"

export SUMO_HOME="/usr/share/sumo"
export PYTHONPATH="${ROOT}/src:/usr/share/sumo/tools:${PYTHONPATH:-}"
export PATH="/usr/share/sumo/bin:${PATH}"

cd "${ROOT}"
mkdir -p artifacts/tscdl

LOG="artifacts/tscdl/${TAG}.log"
PIDFILE="artifacts/tscdl/${TAG}.pid"

# Detached training: closing the terminal/progress window must not kill the
# run (same pattern as scripts/launch_training.sh).
nohup "${PYTHON}" src/tsc_thesis/baselines/tsc_delaylight/train_full.py \
  --scenario "${SCENARIO}" \
  --model "${MODEL}" \
  --total_timesteps "${STEPS}" \
  --num_envs "${ENVS}" \
  --vec_env subproc \
  --n_steps "${N_STEPS}" \
  --batch_size 256 \
  --eval_freq 0 \
  --checkpoint_freq 20000 \
  --seed "${SEED}" \
  --tag "${TAG}" > "${LOG}" 2>&1 &
PID=$!
echo "${PID}" > "${PIDFILE}"
echo "[TDL] launched pid=${PID} log=${LOG}"

# One reusable progress window per run (scripts/open_progress_window.sh).
if [ "${PROGRESS_WINDOW:-1}" != "0" ]; then
  setsid "${ROOT}/scripts/open_progress_window.sh" >/dev/null 2>&1 &
fi
