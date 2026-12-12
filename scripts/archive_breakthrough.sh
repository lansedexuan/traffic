#!/usr/bin/env bash
# Archive the raw records of the breakthrough delay-fill experiments.
#
# Contents (all paths are copied into tar.gz archives; originals are kept):
#   eval_raw.tar.gz        raw tripinfo/statistic XML + summary.json for the
#                          main, ablation, sweep, refine, training-seed and
#                          multi-scene runs
#   training_raw.tar.gz    full training logs, guard JSONL, final model,
#                          vec_normalize.pkl and tensorboard for the training runs
#   predictor_data.tar.gz  GA-ACP checkpoints, processed datasets and collected
#                          transition episodes
#   meta.tar.gz            STATE/PROGRESS/daily/decisions, registry, per-run
#                          result JSONs and this script
#   MANIFEST.json          archive sizes/checksums + git SHA + file counts
#   SHA256SUMS             checksum file
#
# Usage: scripts/archive_breakthrough.sh [out_dir]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${ROOT}/archives/breakthrough_2026-12-12}"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

mkdir -p "${OUT}"
shopt -s nullglob

EVAL_LIST="${TMP}/eval.list"
TRAIN_LIST="${TMP}/train.list"
DATA_LIST="${TMP}/data.list"
META_LIST="${TMP}/meta.list"
: > "${EVAL_LIST}"; : > "${TRAIN_LIST}"; : > "${DATA_LIST}"; : > "${META_LIST}"

add_eval() {
  local p
  for p in "$@"; do
    [ -e "${p}" ] && printf '%s\n' "${p#${ROOT}/}" >> "${EVAL_LIST}"
  done
}
add_train() {
  local p
  for p in "$@"; do
    [ -e "${p}" ] && printf '%s\n' "${p#${ROOT}/}" >> "${TRAIN_LIST}"
  done
}
add_data() {
  local p
  for p in "$@"; do
    [ -e "${p}" ] && printf '%s\n' "${p#${ROOT}/}" >> "${DATA_LIST}"
  done
}
add_meta() {
  local p
  for p in "$@"; do
    [ -e "${p}" ] && printf '%s\n' "${p#${ROOT}/}" >> "${META_LIST}"
  done
}

# ---------------------------------------------------------------- eval raw
# ENV-2 main / delay sweep / ablations / training-seed replications.
for pre in s1 s1001 s1002 s1003; do
  for suf in \
    d0_r d20_nofill_r d100_nofill_r d20_fill_r d100_fill_r \
    d20_repeat_r d100_repeat_r d20_noaction_r \
    fill_d1_r fill_d2_r fill_d3_r fill_d8_r fill_d12_r fill_d16_r \
    nofill_d1_r nofill_d2_r nofill_d3_r nofill_d8_r \
    d20_fill_ref0_r d20_fill_ref0.1_r d20_fill_ref0.3_r \
    seed1_d4_fill_r seed1_d20_fill_r \
    seed2_d4_fill_r seed2_d20_fill_r \
    seed3_d4_fill_r seed3_d20_fill_r \
    seed3_d4_fill_origpred_r seed3_d20_fill_origpred_r \
    seed3_d0_r seed3_d20_nofill_r \
    t19_d20_fill_r; do
    add_eval "${ROOT}"/artifacts/tscdl/eval_full/${pre}_${suf}*
  done
done
# T15 delay-trained reference (seed 1001 only).
add_eval "${ROOT}"/artifacts/tscdl/eval_full/s1_t15_d20_r*
# Legacy (pre seed-fix) key records for traceability.
add_eval \
  "${ROOT}"/artifacts/tscdl/eval_full/fill_d20_r*_test \
  "${ROOT}"/artifacts/tscdl/eval_full/fill_d100_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/repeat_d20_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/d100_repeat_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/noaction_fill_d20_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/nofill_d100_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/t11_at_d20_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/e1_d20_r* \
  "${ROOT}"/artifacts/tscdl/eval_full/sweep_fill_d* \
  "${ROOT}"/artifacts/tscdl/eval_full/sweep_nofill_d*
# Multi-scene ENV-1 / ENV-3 (seed 1, seed 2, seed 3).
for pre in s1 s1001 s1002 s1003; do
  for suf in \
    tdl_env1_three_1m_d0_r tdl_env1_three_1m_d20_nofill_r \
    tdl_env1_three_1m_d20_fill_r tdl_env1_three_1m_d100_nofill_r \
    tdl_env1_three_1m_d100_fill_r tdl_env1_three_1m_d20_repeat_r \
    tdl_env1_three_1m_d100_repeat_r tdl_env1_three_1m_d20_noaction_r \
    tdl_env1_three_1m_s2_d0_r tdl_env1_three_1m_s2_d20_nofill_r \
    tdl_env1_three_1m_s2_d20_fill_r tdl_env1_three_1m_s2_d100_nofill_r \
    tdl_env1_three_1m_s2_d100_fill_r \
    tdl_env1_three_1m_s3_d0_r tdl_env1_three_1m_s3_d20_nofill_r \
    tdl_env1_three_1m_s3_d20_fill_r tdl_env1_three_1m_s3_d100_nofill_r \
    tdl_env1_three_1m_s3_d100_fill_r \
    tdl_env3_six_1m_d0_r tdl_env3_six_1m_d20_nofill_r \
    tdl_env3_six_1m_d20_fill_r tdl_env3_six_1m_d100_nofill_r \
    tdl_env3_six_1m_d100_fill_r tdl_env3_six_1m_d20_repeat_r \
    tdl_env3_six_1m_d100_repeat_r tdl_env3_six_1m_d20_noaction_r \
    tdl_env3_six_1m_s2_d0_r tdl_env3_six_1m_s2_d20_nofill_r \
    tdl_env3_six_1m_s2_d20_fill_r tdl_env3_six_1m_s2_d100_nofill_r \
    tdl_env3_six_1m_s2_d100_fill_r \
    tdl_env3_six_1m_s3_d0_r tdl_env3_six_1m_s3_d20_nofill_r \
    tdl_env3_six_1m_s3_d20_fill_r tdl_env3_six_1m_s3_d100_nofill_r \
    tdl_env3_six_1m_s3_d100_fill_r \
    tdl_env1_three_d20_1m_d20_r tdl_env3_six_d20_1m_d20_r; do
    add_eval "${ROOT}"/artifacts/tscdl/eval_full/${pre}_${suf}*
  done
done

# ------------------------------------------------------------- training raw
for tag in \
  tdl_e1_codehp_1m_v1 tdl_e1_d20_1m_v1 tdl_e2_d20fill_1m_v1 \
  tdl_e1_codehp_1m_s2 tdl_e1_codehp_1m_s3 \
  tdl_env1_three_1m tdl_env1_three_1m_s2 tdl_env1_three_1m_s3 \
  tdl_env3_six_1m tdl_env3_six_1m_s2 tdl_env3_six_1m_s3 \
  tdl_env1_three_d20_1m tdl_env3_six_d20_1m; do
  add_train \
    "${ROOT}/artifacts/tscdl/${tag}.log" \
    "${ROOT}/artifacts/tscdl/${tag}.guard.jsonl" \
    "${ROOT}/artifacts/tscdl/${tag}/model/final_model.zip" \
    "${ROOT}/artifacts/tscdl/${tag}/model/vec_normalize.pkl" \
    "${ROOT}/artifacts/tscdl/${tag}/tensorboard"
done

# ------------------------------------------------------- predictors / data
add_data "${ROOT}"/checkpoints/tdl_ga_acp_*.pt
for f in "${ROOT}"/data/processed/TDL_*.npz; do
  [ -e "${f}" ] && add_data "${f}"
done
add_data \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_codehp \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_codehp_s1 \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_codehp_s2 \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_codehp_s3 \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_tdl_env1_three_1m \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_tdl_env1_three_1m_s2 \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_tdl_env1_three_1m_s3 \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_tdl_env3_six_1m \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_tdl_env3_six_1m_s2 \
  "${ROOT}"/artifacts/tscdl/incrementA/transitions_tdl_env3_six_1m_s3

# ------------------------------------------------------------------- meta
add_meta \
  "${ROOT}/docs/00_STATE.md" "${ROOT}/docs/08_PROGRESS.md" \
  "${ROOT}/docs/09_DECISIONS.md" "${ROOT}/docs/30_DELAY_FILL_METHOD.md" \
  "${ROOT}/docs/31_DELAY_RESULTS_TABLE.md" "${ROOT}/docs/daily/2026-12-12.md" \
  "${ROOT}/experiments/registry.yaml" "${ROOT}/scripts/archive_breakthrough.sh"
for d in "${ROOT}"/results/T1* "${ROOT}"/results/T2* "${ROOT}"/results/T3*; do
  [ -e "${d}" ] && add_meta "${d}"
done

# Deduplicate while preserving absolute paths in the lists is not needed:
# tar -T accepts relative paths when -C ROOT is used.
sort -u -o "${EVAL_LIST}" "${EVAL_LIST}"
sort -u -o "${TRAIN_LIST}" "${TRAIN_LIST}"
sort -u -o "${DATA_LIST}" "${DATA_LIST}"
sort -u -o "${META_LIST}" "${META_LIST}"

echo "[archive] eval entries:   $(wc -l < "${EVAL_LIST}")"
echo "[archive] train entries:  $(wc -l < "${TRAIN_LIST}")"
echo "[archive] data entries:   $(wc -l < "${DATA_LIST}")"
echo "[archive] meta entries:   $(wc -l < "${META_LIST}")"

tar -czf "${OUT}/eval_raw.tar.gz" -C "${ROOT}" -T "${EVAL_LIST}"
tar -czf "${OUT}/training_raw.tar.gz" -C "${ROOT}" -T "${TRAIN_LIST}"
tar -czf "${OUT}/predictor_data.tar.gz" -C "${ROOT}" -T "${DATA_LIST}"
tar -czf "${OUT}/meta.tar.gz" -C "${ROOT}" -T "${META_LIST}"

cd "${OUT}"
sha256sum ./*.tar.gz > SHA256SUMS

python3 - "${OUT}" "${ROOT}" "${EVAL_LIST}" "${TRAIN_LIST}" "${DATA_LIST}" "${META_LIST}" <<'PY'
import hashlib, json, os, subprocess, sys
from datetime import datetime
out, root, ev, tr, da, meta = sys.argv[1:7]
def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
archives={}
for name in ["eval_raw.tar.gz","training_raw.tar.gz","predictor_data.tar.gz","meta.tar.gz"]:
    p=os.path.join(out,name)
    archives[name]={"bytes":os.path.getsize(p),"sha256":sha256(p)}
def count(p):
    try:
        return sum(1 for _ in open(p))
    except Exception:
        return None
try:
    git_sha=subprocess.check_output(["git","-C",root,"rev-parse","HEAD"],text=True).strip()
    git_status=subprocess.check_output(["git","-C",root,"status","--short"],text=True).strip().splitlines()
except Exception:
    git_sha=None; git_status=[]
manifest={
 "created":datetime.now().astimezone().isoformat(timespec="seconds"),
 "project":"TSC-Thesis delay-fill breakthrough experiments",
 "git_sha":git_sha,
 "git_dirty":bool(git_status),
 "note":"Originals remain under artifacts/, checkpoints/, data/processed/ and results/. Archives are compressed copies for persistence; copy them to external storage as well.",
 "archives":archives,
 "eval_tag_count":count(ev),
 "training_file_count":count(tr),
 "data_entry_count":count(da),
 "meta_entry_count":count(meta),
 "restore":"tar -xzf <archive>.tar.gz -C /home/dk/ZYXProjects/tsc_thesis",
}
json.dump(manifest,open(os.path.join(out,"MANIFEST.json"),"w"),indent=2,ensure_ascii=False)
print(json.dumps(manifest,indent=2,ensure_ascii=False))
PY

echo "[archive] DONE -> ${OUT}"
ls -lh "${OUT}"
