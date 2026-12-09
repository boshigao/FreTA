#!/usr/bin/env bash
set -euo pipefail

DATASET="exchange_rate"
PRED_LEN=336
MODEL="iTransformer"
LR=1e-3
CUTOFF=10
POLY=3

if [[ $# -gt 2 ]]; then
    echo "Usage: $0 [DATA_ROOT] [GPU]" >&2
    exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DATA_ROOT_INPUT="${1:-data}"
GPU="${2:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${DATA_ROOT_INPUT}" == /* ]]; then
    DATA_ROOT="$(realpath -m "${DATA_ROOT_INPUT}")"
else
    DATA_ROOT="$(realpath -m "${PROJECT_ROOT}/${DATA_ROOT_INPUT}")"
fi
if [[ "${PYTHON_BIN}" != /* ]]; then
    PYTHON_BIN="$(command -v "${PYTHON_BIN}" || true)"
fi
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints/${MODEL}/${DATASET}_${PRED_LEN}"
RESULT_DIR="${PROJECT_ROOT}/results/freta/${MODEL}/${DATASET}_${PRED_LEN}"

if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "Data root not found: ${DATA_ROOT}" >&2
    exit 2
fi
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found or not executable" >&2
    exit 2
fi
if [[ ! -f "${CHECKPOINT_DIR}/checkpoint_best.pth" ]]; then
    echo "Checkpoint not found; run train.sh first: ${CHECKPOINT_DIR}/checkpoint_best.pth" >&2
    exit 2
fi

mkdir -p "${RESULT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export FRETA_CLOSED_FORM_SCALE=0.20

"${PYTHON_BIN}" "${PROJECT_ROOT}/run_freta.py" \
    DATA.BASE_DIR "${DATA_ROOT}" \
    DATA.NAME "${DATASET}" \
    DATA.PRED_LEN "${PRED_LEN}" \
    MODEL.NAME "${MODEL}" \
    MODEL.pred_len "${PRED_LEN}" \
    TRAIN.CHECKPOINT_DIR "${CHECKPOINT_DIR}" \
    RESULT_DIR "${RESULT_DIR}" \
    TTA.SOLVER.BASE_LR "${LR}" \
    TTA.SOLVER.WEIGHT_DECAY 0.0 \
    TTA.SPECTRAL.CUTOFF_FREQ "${CUTOFF}" \
    TTA.SPECTRAL.POLY_ORDER "${POLY}" \
    TTA.SPECTRAL.STEPS 1 \
    TTA.RANK 16 \
    DATA_LOADER.NUM_WORKERS 0 \
    > "${RESULT_DIR}/output.txt" 2>&1

echo "FreTA complete: ${RESULT_DIR}/output.txt"
