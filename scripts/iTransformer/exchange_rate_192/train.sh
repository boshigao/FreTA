#!/usr/bin/env bash
set -euo pipefail

DATASET="exchange_rate"
PRED_LEN=192
MODEL="iTransformer"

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
LOG_DIR="${PROJECT_ROOT}/results/train/${MODEL}/${DATASET}_${PRED_LEN}"

if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "Data root not found: ${DATA_ROOT}" >&2
    exit 2
fi
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found or not executable" >&2
    exit 2
fi

mkdir -p "${CHECKPOINT_DIR}" "${LOG_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/train.py" \
    DATA.BASE_DIR "${DATA_ROOT}" \
    DATA.NAME "${DATASET}" \
    DATA.PRED_LEN "${PRED_LEN}" \
    MODEL.NAME "${MODEL}" \
    MODEL.pred_len "${PRED_LEN}" \
    TRAIN.CHECKPOINT_DIR "${CHECKPOINT_DIR}" \
    > "${LOG_DIR}/output.txt" 2>&1

echo "Training complete: ${CHECKPOINT_DIR}/checkpoint_best.pth"
