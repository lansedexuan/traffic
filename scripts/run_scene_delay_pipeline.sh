#!/usr/bin/env bash
# Per-scenario delay-fill pipeline:
#   collect 20 episodes -> GA-ACP dataset -> predictor -> eval
#   (D0, D20 no-fill, D20 fill, D100 no-fill, D100 fill; 5 routes x 3 SUMO seeds)
#
# Usage: scripts/run_scene_delay_pipeline.sh <scenario> <policy_tag> <n_actions>
# Example: scripts/run_scene_delay_pipeline.sh train_three_3 tdl_env1_three_1m 3
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="$1"
TAG="$2"
N_ACTIONS="$3"
PY="${PY:-/home/dk/anaconda3/envs/phase0_tscdl/bin/python}"
POLICY="artifacts/tscdl/${TAG}/model/final_model.zip"
VEC="artifacts/tscdl/${TAG}/model/vec_normalize.pkl"
TRANS="artifacts/tscdl/incrementA/transitions_${TAG}"
DATA="data/processed/TDL_${SCENARIO}_ds_${TAG}.npz"
CKPT="checkpoints/tdl_ga_acp_${TAG}.pt"

export SUMO_HOME="/usr/share/sumo"
export PYTHONPATH="${ROOT}/src:/usr/share/sumo/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "${ROOT}"

if [ ! -f "${POLICY}" ]; then
  echo "[scene-pipeline] missing policy ${POLICY}" >&2
  exit 1
fi

echo "[scene-pipeline] ${SCENARIO}/${TAG}: collect $(date '+%F %T')"
"${PY}" scripts/collect_tdl_transitions.py \
  --scenario "${SCENARIO}" --model "${POLICY}" \
  --episodes 20 --seed_start 2001 --epsilon 0.3 --out "${TRANS}"

echo "[scene-pipeline] ${SCENARIO}/${TAG}: dataset $(date '+%F %T')"
"${PY}" scripts/build_tdl_ga_acp_dataset.py \
  --src "${TRANS}" --out "${DATA}" --n-actions "${N_ACTIONS}"

echo "[scene-pipeline] ${SCENARIO}/${TAG}: train predictor $(date '+%F %T')"
"${PY}" scripts/train_ga_acp.py train \
  --data "${DATA}" --ckpt "${CKPT}" \
  --epochs 20 --bs 64 --n-actions "${N_ACTIONS}" --seed 42

eval_cfg() {
  local name="$1"; shift
  for S in 1001 1002 1003; do
    for R in 0 1 2 3 4; do
      (
        timeout 900 "${PY}" src/tsc_thesis/baselines/tsc_delaylight/eval_full.py \
          --scenario "${SCENARIO}" --model "${POLICY}" --vecnorm "${VEC}" \
          --model_name etrans --refine 0 --statistic 1 \
          --route "${R}.rou.xml" --num_seconds 4000 --episodes 1 \
          --seed_start "${S}" --tag "s${S}_${TAG}_${name}_r${R}" "$@" \
          > "/tmp/${TAG}_${name}_${S}_${R}.log" 2>&1
      ) &
    done
    wait
  done
  echo "[scene-pipeline] ${SCENARIO}/${TAG}: ${name} done $(date '+%F %T')"
}

echo "[scene-pipeline] ${SCENARIO}/${TAG}: eval $(date '+%F %T')"
eval_cfg d0 --delay 0
eval_cfg d20_nofill --delay 4
eval_cfg d20_fill --delay 4 --delay_fill_predictor "${CKPT}"
eval_cfg d100_nofill --delay 20
eval_cfg d100_fill --delay 20 --delay_fill_predictor "${CKPT}"

echo "[scene-pipeline] ${SCENARIO}/${TAG} ALL DONE $(date '+%F %T')"
