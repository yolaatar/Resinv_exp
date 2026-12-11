#!/bin/bash
# Train one model on one fold, then the evaluations the paper uses (five-fold runs of the size-cue fixes, 12-11).
#     bash q_fold.sh <model_key> <fold> <gpu>
# TEM1 sweep (full grid), TEM2 release images (whole), TEM1-sized TEM2 tiles and 600 px tiles (TEM2 grid), TEM1
# mosaics, the 21 TEM2 test regions. Log: logs/fold_<key>_f<fold>.log; marker logs/fold_<key>_f<fold>.done holds the
# failed steps (empty = all OK).

KEY="${1:?usage: q_fold.sh <model_key> <fold> <gpu>}"
FOLD="${2:?usage: q_fold.sh <model_key> <fold> <gpu>}"
GPU="${3:?usage: q_fold.sh <model_key> <fold> <gpu>}"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${RESINV_PAPER_BASE:-${HOME}/resinv_exp/nnunet_paper}"
LOG="${BASE}/logs/fold_${KEY}_f${FOLD}.log"; DONE="${BASE}/logs/fold_${KEY}_f${FOLD}.done"
export RESINV_PAPER_PREPROCESSED="${BASE}/nnUNet_preprocessed"
TEM2_GRID="0.00236 0.00348 0.00493 0.007 0.01 0.016 0.0213"
rm -f "${DONE}"; failed=()

step() {
    local name="$1"; shift
    echo "[$(date '+%F %T')] START ${name}" | tee -a "${LOG}"
    if "$@"; then echo "[$(date '+%F %T')] OK    ${name}" | tee -a "${LOG}"
    else failed+=("${name}"); echo "[$(date '+%F %T')] FAIL  ${name}" | tee -a "${LOG}"; fi
}

step "train ${KEY} f${FOLD}" bash "${P}/train_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
CKPT="${BASE}/nnUNet_results/$(bash "${P}/train_paper.sh" --list | awk -v k="${KEY}" '$1==k {print $2"/"$3"__"$4}')__2d/fold_${FOLD}/checkpoint_final.pth"
if [ -f "${CKPT}" ]; then
    step "eval tem1"         env DATASET=tem1 bash "${P}/run_eval_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
    step "eval tem2release"  env DATASET=tem2release bash "${P}/run_eval_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
    step "eval tem2tilesfov" env DATASET=tem2tilesfov PX_SIZES="${TEM2_GRID}" bash "${P}/run_eval_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
    step "eval tem2tiles"    env DATASET=tem2tiles PX_SIZES="${TEM2_GRID}" bash "${P}/run_eval_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
    step "eval tem1mosaic"   env DATASET=tem1mosaic PX_SIZES="0.00493 0.007 0.01 0.016 0.0213" bash "${P}/run_eval_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
    step "eval tem2"         env DATASET=tem2 bash "${P}/run_eval_paper.sh" "${KEY}" "${FOLD}" "${GPU}"
else
    failed+=("no checkpoint_final, evaluation skipped")
fi
printf '%s\n' "${failed[@]}" > "${DONE}"
echo "[$(date '+%F %T')] Done. FAILED: ${failed[*]:-none}" | tee -a "${LOG}"
