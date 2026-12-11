#!/usr/bin/env bash
# Per-training-seed delay-fill pipeline:
#   1) collect transitions with the seed's D0 policy (20 episodes, 30% random)
#   2) build the GA-ACP dataset
#   3) train an action-conditioned GA-ACP predictor for that policy
#   4) evaluate delay-fill at D20 and D100 (5 routes x seeds 1001-1003)
#
# Usage: scripts/run_seed_fill_pipeline.sh <seed> [policy_tag]
# Example: scripts/run_seed_fill_pipeline.sh 2 tdl_e1_codehp_1m_s2
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="$1"
TAG="${2:-tdl_e1_codehp_1m_s${SEED}}"
PY="${PY:-/home/dk/anaconda3/envs/phase0_tscdl/bin/python}"
POLICY="artifacts/tscdl/${TAG}/model/final_model.zip"
VEC="artifacts/tscdl/${TAG}/model/vec_normalize.pkl"
TRANS="artifacts/tscdl/incrementA/transitions_codehp_s${SEED}"
DATA="data/processed/TDL_train_four_345_ds_codehp_s${SEED}.npz"
CKPT="checkpoints/tdl_ga_acp_codehp_s${SEED}.pt"

export SUMO_HOME="/usr/share/sumo"
export PYTHONPATH="${ROOT}/src:/usr/share/sumo/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "${ROOT}"

if [ ! -f "${POLICY}" ]; then
  echo "[seed-pipeline] missing policy ${POLICY}" >&2
  exit 1
fi

echo "[seed-pipeline] collect transitions $(date '+%F %T')"
"${PY}" scripts/collect_tdl_transitions.py \
  --model "${POLICY}" --episodes 20 --seed_start 2001 --epsilon 0.3 \
  --out "${TRANS}"

echo "[seed-pipeline] build dataset $(date '+%F %T')"
"${PY}" scripts/build_tdl_ga_acp_dataset.py --src "${TRANS}" --out "${DATA}"

echo "[seed-pipeline] train GA-ACP $(date '+%F %T')"
"${PY}" scripts/train_ga_acp.py train \
  --data "${DATA}" --ckpt "${CKPT}" --epochs 20 --bs 64 --n-actions 4 --seed 42

echo "[seed-pipeline] evaluate D20/D100 fill $(date '+%F %T')"
for D in 4 20; do
  for S in 1001 1002 1003; do
    for R in 0 1 2 3 4; do
      "${PY}" src/tsc_thesis/baselines/tsc_delaylight/eval_full.py \
        --model "${POLICY}" --vecnorm "${VEC}" \
        --scenario train_four_345 --model_name etrans --refine 0 \
        --delay "${D}" --delay_fill_predictor "${CKPT}" \
        --route "${R}.rou.xml" --num_seconds 4000 --episodes 1 --seed_start "${S}" \
        --tag "s${S}_seed${SEED}_d${D}_fill_r${R}" > "/tmp/s${S}_seed${SEED}_d${D}_fill_r${R}.log" 2>&1
    done
  done
done
echo "[seed-pipeline] done seed ${SEED} $(date '+%F %T')"
