#!/bin/bash
# Evaluate one paper-batch model on the TEM1 test set across the paper's pixel-size grid,
# then compute MONAI Dice against GT. Same protocol for every model, so curves are directly
# comparable.
#
# Usage: bash run_eval_paper.sh <model_key> <fold> [gpu]
#        CHECKPOINT=checkpoint_best.pth bash run_eval_paper.sh ...   (supplementary comparison)
#        CANONICAL_PX=0.00236 bash run_eval_paper.sh control 0 0      (canonical-resampling baseline)
#
#   CANONICAL_PX: each target-pixel-size test image is resampled to this pixel size (um/px)
#   before inference and the prediction mapped back, i.e. the usual fallback for a model trained
#   at one pixel size. Results go to <model>_canonical_f<fold>, scored exactly like the others.
#
#   CANONICAL_TAG=_to236 (with CANONICAL_PX): suffix for the result name, so that canonical runs of the
#   same model with different targets do not overwrite each other (multires_canonical_to236_f0).
#
#   CANONICAL_PX_ERROR=k (with CANONICAL_PX): canonical resampling is told a pixel size k times
#   the true one, i.e. wrong metadata. Results go to <model>_canonical_err<k>_f<fold>.
#
#   PX_SIZES="0.00236 0.01": evaluate only these pixel sizes (um/px) instead of the full grid.
#   RESULTS_TAG=_7nm: suffix for the result name (multires_fine_f0_7nm), so a run on extra sizes does not
#   overwrite the existing results of the same model.
#
#   TIMING_IMAGES=N: inference-time run only. Segments the same N test images (fixed random
#   sample) across the grid, writes timing.csv under results_paper/timing/, and skips scoring.
#   Use it to time several models back to back on one idle GPU, so their times are comparable.
#
#   Test set: the 4 TEM1 test subjects in subject_split.json (30 images), native 2.36 nm.
#   TEM2 is not evaluated for now (decision 2026-10-06: too different from TEM1 to be useful).
#
# Grid (25 sizes, nm): log-spaced with ratio ~1.15 over the TEM working range 1-16 nm, with the
# TEM1 and TEM2 native sizes (2.36, 4.93) and the multires training sizes (7, 10, 16) included
# exactly, plus four sparser sizes up to 50 nm, where structures stop being discernible.
#
# Checkpoint: checkpoint_final.pth for every model by default. "best" is picked on each model's
# own validation set, and multires validates on all its resolution copies while control
# validates at native only. In batch 1, control's best epochs were 898-999 but multires' were
# 343-437 in three folds, so "best" would compare a fully trained control against multires
# models with 40% of the training. Final = the same 1000-epoch budget for everyone.
#
# Metrics use --gt-only: an image or class without GT is skipped, never scored against the
# model's own prediction.

set -euo pipefail

MODEL_KEY="${1:?usage: run_eval_paper.sh <model_key> <fold> [gpu]}"
FOLD="${2:?usage: run_eval_paper.sh <model_key> <fold> [gpu]}"
GPU="${3:-0}"
CHECKPOINT="${CHECKPOINT:-checkpoint_final.pth}"

# Pixel sizes in um/px (the unit evaluate_nnunet.py expects).
PX_GRID=(
    0.001 0.00115 0.00132 0.00152 0.00174 0.002 0.00236 0.00264 0.00303 0.00348
    0.004 0.00459 0.00493 0.00606 0.007 0.008 0.00919 0.01 0.01213 0.01393 0.016
    0.0213 0.0283 0.0376 0.05
)
# DATASET=tem2: native test on TEM2 (acquired at 4.93 nm; the 21 annotated ROIs of 10 mice that no
# model saw), at its native size and a short sweep from there. Every subject is a test subject.
DATASET="${DATASET:-tem1}"
# DATASET=tem2release: the 10 annotated images of the TEM2 release itself (DANDI 001350), same grid.
if [ "${DATASET}" = tem2 ] || [ "${DATASET}" = tem2release ]; then
    PX_GRID=(0.00236 0.00348 0.00493 0.007 0.01 0.016 0.0213)
fi
if [ -n "${PX_SIZES:-}" ]; then
    read -r -a PX_GRID <<< "${PX_SIZES}"
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINING_DIR="$(dirname "${HERE}")"
REPO_DIR="$(dirname "${TRAINING_DIR}")"
BASE="${RESINV_PAPER_BASE:-${HOME}/resinv_exp/nnunet_paper}"
RESULTS="${HOME}/resinv_exp/results_paper"
TEM1_DIR="${HOME}/resinv_exp/data/TEM1"
case "${DATASET}" in
    tem1) DATA_DIR="${TEM1_DIR}"; SPLIT_ARGS=(--split-file "${TEM1_DIR}/subject_split.json"); NATIVE_PX=0.00236 ;;
    tem2) DATA_DIR="${HOME}/resinv_exp/data/testset_armand_uaxon"; SPLIT_ARGS=(); NATIVE_PX=0.00493 ;;
    tem2release) DATA_DIR="${HOME}/resinv_exp/data/tem2_release_gt"; SPLIT_ARGS=(); NATIVE_PX=0.00493 ;;
    # Size tests (prepare_size_tests.py): TEM1 test images stitched into large mosaics, TEM2 release cut into tiles.
    tem1mosaic) DATA_DIR="${HOME}/resinv_exp/data/tem1_mosaic"; SPLIT_ARGS=(); NATIVE_PX=0.00236 ;;
    tem2tiles) DATA_DIR="${HOME}/resinv_exp/data/tem2_release_tiles"; SPLIT_ARGS=(); NATIVE_PX=0.00493 ;;
    # The same 8 release images cut into tiles with the field of view of a TEM1 image (prepare_size_tests.py --tem1-fov).
    tem2tilesfov) DATA_DIR="${HOME}/resinv_exp/data/tem2_release_tiles_tem1fov"; SPLIT_ARGS=(); NATIVE_PX=0.00493 ;;
    *) echo "Unknown DATASET ${DATASET} (tem1, tem2, tem2release, tem1mosaic, tem2tiles or tem2tilesfov)"; exit 1 ;;
esac
# shellcheck disable=SC1091
source "${RESINV_VENV:-${HOME}/resinv_exp/venv_resinv_v2}/bin/activate"

# Resolve dataset / trainer / plans from the training registry, so the two never disagree.
eval "$(bash "${HERE}/train_paper.sh" --list | awk -v k="${MODEL_KEY}" '$1==k {print "DS_NAME="$2"; TRAINER="$3"; PLANS="$4}')"
[ -n "${DS_NAME:-}" ] || { echo "Unknown model key ${MODEL_KEY}"; exit 1; }

MODEL_DIR="${BASE}/nnUNet_results/${DS_NAME}/${TRAINER}__${PLANS}__2d"
# Models trained with mirror padding are evaluated with mirror padding (evaluate_nnunet.py use_reflect_padding).
case "${TRAINER}" in *ReflectPad*) export RESINV_PAD_MODE=reflect ;; esac
[ -f "${MODEL_DIR}/fold_${FOLD}/${CHECKPOINT}" ] || { echo "Missing ${MODEL_DIR}/fold_${FOLD}/${CHECKPOINT}"; exit 1; }
SUFFIX=""
[ "${CHECKPOINT}" = checkpoint_final.pth ] || SUFFIX="_${CHECKPOINT%.pth}"
LABEL="${MODEL_KEY}"
CANON_ARGS=()
if [ -n "${CANONICAL_PX:-}" ]; then
    LABEL="${MODEL_KEY}_canonical${CANONICAL_TAG:-}"   # CANONICAL_TAG: e.g. _to236, keeps runs with different targets apart
    CANON_ARGS=(--canonical-px "${CANONICAL_PX}")
    if [ -n "${CANONICAL_PX_ERROR:-}" ]; then
        LABEL="${LABEL}_err${CANONICAL_PX_ERROR}"
        CANON_ARGS+=(--canonical-px-error "${CANONICAL_PX_ERROR}")
    fi
elif [ -n "${CANONICAL_PX_ERROR:-}" ]; then
    echo "CANONICAL_PX_ERROR needs CANONICAL_PX"; exit 1
fi
NAME="${LABEL}_f${FOLD}${SUFFIX}${RESULTS_TAG:-}"   # RESULTS_TAG: e.g. _7nm, a partial rerun that must not overwrite
OUT="${RESULTS}/${DATASET}"
TIMING_ARGS=()
if [ -n "${TIMING_IMAGES:-}" ]; then
    OUT="${RESULTS}/timing"
    TIMING_ARGS=(--max-images "${TIMING_IMAGES}")
fi
mkdir -p "${OUT}" "${BASE}/logs"

echo "=== ${NAME}: ${DATASET} test set, ${#PX_GRID[@]} pixel sizes, ${CHECKPOINT}${CANONICAL_PX:+, canonical resampling to ${CANONICAL_PX} um/px} ==="
CUDA_VISIBLE_DEVICES="${GPU}" python "${TRAINING_DIR}/evaluate_nnunet.py" \
    --model-dir "${MODEL_DIR}" --model-name "${NAME}" \
    --data-dir "${DATA_DIR}" ${SPLIT_ARGS[@]+"${SPLIT_ARGS[@]}"} \
    --original-px "${NATIVE_PX}" --px-sizes "${PX_GRID[@]}" \
    --fold "${FOLD}" --checkpoint "${CHECKPOINT}" ${CANON_ARGS[@]+"${CANON_ARGS[@]}"} \
    ${TIMING_ARGS[@]+"${TIMING_ARGS[@]}"} \
    --output-dir "${OUT}" --gpu-id 0 2>&1 | tee "${BASE}/logs/eval_${NAME}_$(basename "${OUT}").log"

if [ -n "${TIMING_IMAGES:-}" ]; then
    echo "Timing: ${OUT}/${NAME}/*/timing.csv (not scored)"
    exit 0
fi

echo "=== ${NAME}: MONAI Dice vs GT ==="
# Axon and myelin only: TEM1 does not annotate unmyelinated axons, and the models are trained on TEM1.
python "${REPO_DIR}/recompute_metrics.py" --results-dir "${OUT}" \
    --data-dir "${DATA_DIR}" --models "${NAME}" --gt-only --gt-labels axon myelin

echo "Results: ${OUT}/${NAME}/results.csv"
