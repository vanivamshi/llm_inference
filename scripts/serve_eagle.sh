#!/usr/bin/env bash
# OpenAI-compatible server with EAGLE speculative decoding.
# Test: curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
#   -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"Hi"}]}'
set -euo pipefail
K=${K:-3}
DRAFT=${DRAFT:-yuhuili/EAGLE-LLaMA3.1-Instruct-8B}
METHOD=${METHOD:-eagle}
exec vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --speculative-config "{\"method\": \"$METHOD\", \"model\": \"$DRAFT\", \"num_speculative_tokens\": $K, \"draft_tensor_parallel_size\": 1}"
# Acceptance counters are exposed at http://localhost:8000/metrics (vllm:spec_decode_*).
