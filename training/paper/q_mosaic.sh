#!/bin/bash
# Padding-shortcut fix (12-10): train one mosaic variant on fold 0, then evaluate it on every test that separates
# image size from content. Run inside tmux after set_slot <gpu>:
#     bash q_mosaic.sh multires_fine_mosaic 0
#     bash q_mosaic.sh multires_fine_mosaicpad 1
# Optional third argument "extra": afterwards also evaluate multires_fine fold 0 on the TEM2 tiles at 7 nm (the
# size the first tile run skipped), so the comparison has the same grid.
# Log: ~/resinv_exp/nnunet_paper/logs/mosaic_<key>.log; marker ~/resinv_exp/nnunet_paper/logs/mosaic_<key>.done
# holds the list of failed steps (empty = all OK).

KEY="${1:?usage: q_mosaic.sh <model_key> <gpu> [extra]}"
GPU="${2:?usage: q_mosaic.sh <model_key> <gpu> [extra]}"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${RESINV_PAPER_BASE:-${HOME}/resinv_exp/nnunet_paper}"
LOG="${BASE}/logs/mosaic_${KEY}.log"
DONE="${BASE}/logs/mosaic_${KEY}.done"
# Preprocessed data on /home, not the /tmp default (tmpfs in RAM, wiped at reboot): ~15 GB per dataset.
export RESINV_PAPER_PREPROCESSED="${BASE}/nnUNet_preprocessed"
rm -f "${DONE}"
failed=()

step() {  # <name> <command...>
    local name="$1"; shift
    echo "[$(date '+%F %T')] START ${name}" | tee -a "${LOG}"
    if "$@"; then echo "[$(date '+%F %T')] OK    ${name}" | tee -a "${LOG}"
    else failed+=("${name}"); echo "[$(date '+%F %T')] FAIL  ${name}" | tee -a "${LOG}"; fi
}

step "train ${KEY} f0" bash "${P}/train_paper.sh" "${KEY}" 0 "${GPU}"
if [ -f "${BASE}/nnUNet_results/$(bash "${P}/train_paper.sh" --list | awk -v k="${KEY}" '$1==k {print $2"/"$3"__"$4}')__2d/fold_0/checkpoint_final.pth" ]; then
    step "eval tem1"        env DATASET=tem1 bash "${P}/run_eval_paper.sh" "${KEY}" 0 "${GPU}"
    step "eval tem2release" env DATASET=tem2release bash "${P}/run_eval_paper.sh" "${KEY}" 0 "${GPU}"
    step "eval tem2tiles"   env DATASET=tem2tiles PX_SIZES="0.00493 0.007 0.01 0.016 0.0213" bash "${P}/run_eval_paper.sh" "${KEY}" 0 "${GPU}"
    step "eval tem2tilesfov" env DATASET=tem2tilesfov PX_SIZES="0.00493 0.007 0.01 0.016 0.0213" bash "${P}/run_eval_paper.sh" "${KEY}" 0 "${GPU}"
    step "eval tem1mosaic"  env DATASET=tem1mosaic PX_SIZES="0.00493 0.007 0.01 0.016 0.0213" bash "${P}/run_eval_paper.sh" "${KEY}" 0 "${GPU}"
    step "eval tem2"        env DATASET=tem2 bash "${P}/run_eval_paper.sh" "${KEY}" 0 "${GPU}"
else
    failed+=("no checkpoint_final, evaluation skipped")
fi
if [ "${3:-}" = extra ]; then
    # RESULTS_TAG: separate result folder (multires_fine_f0_7nm), so the existing 4-size tile results are kept.
    step "eval tem2tiles 7nm multires_fine" env DATASET=tem2tiles PX_SIZES="0.007" RESULTS_TAG=_7nm \
        bash "${P}/run_eval_paper.sh" multires_fine 0 "${GPU}"
fi
printf '%s\n' "${failed[@]}" > "${DONE}"
echo "[$(date '+%F %T')] Done. FAILED: ${failed[*]:-none}" | tee -a "${LOG}"
