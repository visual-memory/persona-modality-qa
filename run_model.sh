#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?Specify MODEL (e.g. Qwen/Qwen3.5-9B)}"
MODALITIES="${MODALITIES:-Text,Image,Assisted Image}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"

BATCHES="${BATCHES:-512 256 128 64 32 16 8 4 2 1}"

mkdir -p logs results
[[ -s data/manifest.json && -s data/personas.json ]] || { echo "Missing manifest.json or personas.json" >&2; exit 1; }

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

echo "=== Model: $MODEL | Modalities: $MODALITIES | HF_HOME: ${HF_HOME:-unset} ==="

server_pid=''
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=''
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

model_slug="${MODEL//\//__}"
hf_root="${HF_HOME:-$HOME/.cache/huggingface}"
model_cache_dir="$hf_root/hub/models--${MODEL//\//--}"
if [[ -d "$model_cache_dir/snapshots" ]] && [[ -n "$(ls -A "$model_cache_dir/snapshots" 2>/dev/null)" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "Using cached model offline from $model_cache_dir"
fi

for batch in $BATCHES; do
  log="logs/vllm-${model_slug}-b${batch}.log"
  echo "Starting vLLM for $MODEL with max-num-seqs=$batch; context=$MAX_MODEL_LEN; max_tokens=$MAX_TOKENS"
  vllm serve "$MODEL" \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$batch" \
    --gpu-memory-utilization 0.90 > "$log" 2>&1 &
  server_pid=$!

  ready=0
  for ((i=0; i<600; i++)); do
    if curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      break
    fi
    sleep 2
  done

  rc=1
  if [[ "$ready" == 1 ]]; then
    args=(--model "$MODEL" --modalities "$MODALITIES" --port 8000 --concurrency "$batch" --max-tokens "$MAX_TOKENS")
    if [[ -n "${SMOKE:-}" ]]; then
      args+=(--smoke "$SMOKE")
    fi
    python3 generate_sauron.py "${args[@]}" && rc=0 || rc=$?
  else
    echo "vLLM server failed to become ready at batch=$batch"
    tail -n 30 "$log" || true
  fi

  cleanup

  if [[ "$rc" == 0 ]]; then
    echo "Run completed for $MODEL ($MODALITIES) at batch=$batch"
    # Only delete the model weights from HF cache if ALL 3 modalities have 0 pending tasks.
    if python3 generate_sauron.py --model "$MODEL" --modalities "Text,Image,Assisted Image" --check-pending; then
      hf_root="${HF_HOME:-$HOME/.cache/huggingface}"
      model_cache_dir="$hf_root/hub/models--${MODEL//\//--}"
      if [[ -d "$model_cache_dir" ]]; then
        echo "All modalities complete for $MODEL. Removing HF cache: $model_cache_dir"
        rm -rf "$model_cache_dir"
      fi
    else
      echo "Model $MODEL still has pending tasks in other modalities; keeping HF cache."
    fi
    exit 0
  fi

  if grep -Eiq 'out.of.memory|outofmemory|insufficient.*memory|not enough.*memory|no available memory|available gpu memory.*less than|kv cache.*memory|cuda.*oom' "$log"; then
    echo "OOM detected at batch=$batch; stepping down..."
    continue
  fi

  if [[ "$rc" == 75 ]]; then
    echo "vLLM server died mid-run at batch=$batch; stepping down..."
    continue
  fi

  echo "Failure without identified GPU OOM (code $rc); inspect $log" >&2
  exit "$rc"
done

echo "Exhausted all batch sizes (512..1) for $MODEL" >&2
exit 1
