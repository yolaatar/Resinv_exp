#!/bin/bash
# Image size vs content at coarse pixel sizes (does padding act as a scale cue?). Fold 0, three methods.
#   tem1mosaic: TEM1 test images stitched into 2 mosaics of 12, sizes 4.93-21.3 nm (large inputs at coarse sizes)
#   tem2tiles:  the 8 full TEM2 release images cut into 72 tiles of 600 px, sizes 4.93-21.3 nm (small inputs)
# Usage (tassan, in tmux, after set_slot <gpu>):  bash run_size_tests.sh <gpu>
# Needs:   python prepare_size_tests.py ...   (~/resinv_exp/data/tem1_mosaic, ~/resinv_exp/data/tem2_release_tiles)
# Results: ~/resinv_exp/results_paper/{tem1mosaic,tem2tiles}/<model>_f0/results.csv
# Log:     ~/resinv_exp/nnunet_paper/logs/size_tests.log

GPU="${1:?usage: run_size_tests.sh <gpu>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${RESINV_PAPER_BASE:-${HOME}/resinv_exp/nnunet_paper}/logs/size_tests.log"
mkdir -p "$(dirname "${LOG}")"
export PX_SIZES

failed=()
for ds in tem1mosaic tem2tiles; do
    if [ "${ds}" = tem1mosaic ]; then PX_SIZES="0.00493 0.007 0.01 0.016 0.0213"; else PX_SIZES="0.00493 0.01 0.016 0.0213"; fi
    for run in multires_fine control canonical; do
        echo "[$(date '+%F %T')] START ${ds} ${run}" | tee -a "${LOG}"
        if [ "${run}" = canonical ]; then
            DATASET="${ds}" CANONICAL_PX=0.00236 bash "${HERE}/run_eval_paper.sh" control 0 "${GPU}"
        else
            DATASET="${ds}" bash "${HERE}/run_eval_paper.sh" "${run}" 0 "${GPU}"
        fi
        rc=$?
        if [ "${rc}" -eq 0 ]; then echo "[$(date '+%F %T')] OK    ${ds} ${run}" | tee -a "${LOG}"
        else failed+=("${ds}:${run}"); echo "[$(date '+%F %T')] FAIL  ${ds} ${run} (exit ${rc})" | tee -a "${LOG}"; fi
    done
done
echo "[$(date '+%F %T')] Done. FAILED: ${failed[*]:-none}" | tee -a "${LOG}"
[ "${#failed[@]}" -eq 0 ]
