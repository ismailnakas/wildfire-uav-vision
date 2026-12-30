#!/usr/bin/env bash
# ==============================================================================
# NVIDIA Jetson Nano (4 GB) & Jetson Orin NX/Nano TensorRT Engine Builder
# Automatically selects optimal workspace, resolution & precision per SoC:
#   - Jetson Nano (Maxwell sm_53, 4 GB RAM) -> 416x416 FP16, 512 MB workspace
#   - Jetson Orin Nano / Orin NX (Ampere sm_87) -> 640x640 FP16 (or INT8), 2048 MB
# ==============================================================================
set -euo pipefail

ONNX_PATH="${1:-models/trained/fire_seg_v1_nano416.onnx}"
ENGINE_OUT="${2:-models/trained/fire_seg_v1.engine}"
MODE="${3:-fp16}" # fp16 | int8
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

if [[ ! -x "${TRTEXEC}" ]] && command -v trtexec >/dev/null 2>&1; then
    TRTEXEC="$(command -v trtexec)"
fi

if [[ ! -f "${ONNX_PATH}" ]]; then
    echo "[ERROR] ONNX model not found: ${ONNX_PATH}"
    echo "Export first: python scripts/benchmark_export.py --export-nano"
    exit 1
fi

SOC_MODEL="Unknown"
if [[ -f /proc/device-tree/model ]]; then
    SOC_MODEL="$(tr -d '\0' < /proc/device-tree/model)"
fi
echo "[JETSON] Detected Platform: ${SOC_MODEL}"

# Lock maximum performance power mode & clocks if running with sudo on Jetson
if command -v nvpmodel >/dev/null 2>&1 && [[ "${EUID}" -eq 0 ]]; then
    nvpmodel -m 0 || true
    jetson_clocks || true
fi

WORKSPACE_MB=2048
PREC_FLAGS="--fp16"

if [[ "${SOC_MODEL}" == *"Jetson Nano"* ]] && [[ "${SOC_MODEL}" != *"Orin"* ]]; then
    # Classic Jetson Nano 4GB (Maxwell GM20B sm_53): native FP16, tight 512MB workspace, no INT8 Tensor Cores
    WORKSPACE_MB=512
    PREC_FLAGS="--fp16"
    echo "[JETSON NANO 4GB] Applying Maxwell sm_53 low-memory profile (FP16, workspace=${WORKSPACE_MB}MB)"
elif [[ "${MODE}" == "int8" ]]; then
    PREC_FLAGS="--fp16 --int8 --calib=deploy/jetson/fire_seg_int8.calib"
    echo "[JETSON ORIN/XAVIER] Applying Tensor Core INT8+FP16 mixed precision"
fi

echo "[BUILD] Compiling ${ONNX_PATH} -> ${ENGINE_OUT} ..."
"${TRTEXEC}" \
    --onnx="${ONNX_PATH}" \
    --saveEngine="${ENGINE_OUT}" \
    ${PREC_FLAGS} \
    --memPoolSize=workspace:${WORKSPACE_MB}M \
    --avgRuns=50 \
    --warmUp=1000

echo "[READY] Serialized TensorRT engine saved to: ${ENGINE_OUT}"
