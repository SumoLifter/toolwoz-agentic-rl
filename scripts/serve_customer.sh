#!/usr/bin/env bash
set -euo pipefail
: "${TOOLWOZ_CUSTOMER_MODEL:?Set TOOLWOZ_CUSTOMER_MODEL to the local Qwen3-8B directory}"
export VLLM_USE_V1=${VLLM_USE_V1:-0}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
exec "${CUSTOMER_PYTHON:-python}" -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port "${TOOLWOZ_CUSTOMER_PORT:-18943}" \
  --model "$TOOLWOZ_CUSTOMER_MODEL" --served-model-name toolwoz-customer --dtype half \
  --enforce-eager --max-model-len 6144 --gpu-memory-utilization 0.88 --max-num-seqs 40 \
  --max-num-batched-tokens 6144 --disable-log-requests
