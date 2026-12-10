#!/bin/bash
# TEM2 release tiles on the full TEM2 grid, three methods, several folds (Fig. 4: small images + tiles as one line).
# The first tile run (run_size_tests.sh) covered fold 0 at 4.93-21.3 nm only; this one adds 2.36, 3.48 and 7 nm and
# all folds, so the combined line has the same images at every size. Results get the tag _grid
# (results_paper/tem2tiles/<model>_f<k>_grid) and never overwrite the fold-0 size-test results.
# Run inside tmux after set_slot <gpu>:   bash q_tiles_grid.sh <gpu> <fold> [<fold> ...]
# Log: ~/resinv_exp/nnunet_paper/logs/tiles_grid_gpu<gpu>.log, marker ...gpu<gpu>.done (failed steps, empty = all OK)

GPU="${1:?usage: q_tiles_grid.sh <gpu> <fold> [<fold> ...]}"; shift
[ "$#" -gt 0 ] || { echo "give at least one fold"; exit 1; }
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${RESINV_PAPER_BASE:-${HOME}/resinv_exp/nnunet_paper}"
LOG="${BASE}/logs/tiles_grid_gpu${GPU}.log"; DONE="${BASE}/logs/tiles_grid_gpu${GPU}.done"
export DATASET=tem2tiles PX_SIZES="0.00236 0.00348 0.00493 0.007 0.01 0.016 0.0213" RESULTS_TAG=_grid
rm -f "${DONE}"; failed=()
for fold in "$@"; do
    for run in multires_fine control canonical; do
        echo "[$(date '+%F %T')] START ${run} f${fold}" | tee -a "${LOG}"
        if [ "${run}" = canonical ]; then CANONICAL_PX=0.00236 bash "${P}/run_eval_paper.sh" control "${fold}" "${GPU}"
        else bash "${P}/run_eval_paper.sh" "${run}" "${fold}" "${GPU}"; fi
        if [ $? -eq 0 ]; then echo "[$(date '+%F %T')] OK    ${run} f${fold}" | tee -a "${LOG}"
        else failed+=("${run}:f${fold}"); echo "[$(date '+%F %T')] FAIL  ${run} f${fold}" | tee -a "${LOG}"; fi
    done
done
printf '%s\n' "${failed[@]}" > "${DONE}"
echo "[$(date '+%F %T')] Done. FAILED: ${failed[*]:-none}" | tee -a "${LOG}"
