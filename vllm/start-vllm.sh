#!/usr/bin/env bash
# Alternative: vLLM day-0 Qwen4 image + built-in MTP (1 draft token). Slower decode than the SGLang + DFlash2
# setup in ../start.sh, but faster prompt processing and it has prefix caching. See the README table.
set -euo pipefail
MODELS_DIR=${MODELS_DIR:-$HOME/qwen4}
TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4}
IMAGE=${IMAGE:-vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67}
NAME=${NAME:-qwen4-vllm}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b-nvfp4}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-262144}
# ENGRAM_MODE=ram keeps the n-gram table in memory (needs MEM_FRACTION ~0.68, faster on my Spark);
# ENGRAM_MODE=disk reads it from the SSD (works at 0.62, much bigger KV pool).
ENGRAM_MODE=${ENGRAM_MODE:-ram}
MEM_FRACTION=${MEM_FRACTION:-$([[ $ENGRAM_MODE == ram ]] && echo 0.68 || echo 0.62)}
MTP_N=${MTP_N:-1}
args=(serve /models/target --trust-remote-code --served-model-name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  --tensor-parallel-size 1 --max-model-len "$CONTEXT_LENGTH" --max-num-seqs 4
  --gpu-memory-utilization "$MEM_FRACTION" --enable-prefix-caching --disable-flashinfer-autotune
  --max-num-batched-tokens 8192 --kv-cache-dtype fp8 --enable-auto-tool-choice
  --reasoning-parser qwen4 --tool-call-parser qwen4)
[[ $ENGRAM_MODE == disk ]] && args+=(--engram-config '{"disk_offload":true}')
[[ $MTP_N != 0 ]] && args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_N,\"index_share_for_mtp_iteration\":true}")
docker rm "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart "${RESTART_POLICY:-unless-stopped}" --gpus all --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_USE_RUST_FRONTEND=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e CUTE_DSL_ARCH=sm_121a \
  -v "$TARGET_DIR:/models/target:ro" -v "$MODELS_DIR/cache-vllm:/root/.cache" \
  --entrypoint vllm "$IMAGE" "${args[@]}" "$@"
