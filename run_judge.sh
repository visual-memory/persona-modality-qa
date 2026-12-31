#!/usr/bin/env bash
set -euo pipefail

JUDGE_MODEL="${JUDGE_MODEL:-openai/gpt-oss-120b}"
HF_REPO="${HF_REPO:-visual-memory/Persona-Modality-QA-Responses}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
BATCHES="${BATCHES:-256 128 64 32 16 8 4 2 1}"

mkdir -p logs results
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

# Ensure evaluation dependencies exist in a project-local venv
export PYTHONNOUSERSITE=1
if [[ ! -d .venv_eval ]]; then
  python3 -m venv --without-pip --system-site-packages .venv_eval
fi
. .venv_eval/bin/activate
python3 -m pip install -q aiohttp pyarrow huggingface_hub llm-guard

echo "=== Judge Model: $JUDGE_MODEL | HF Repo: $HF_REPO ==="

extra_args=()
if [[ -n "${CONFIGS:-}" ]]; then
  read -r -a cfg_arr <<< "$CONFIGS"
  extra_args+=(--configs "${cfg_arr[@]}")
fi
if [[ -n "${SPLITS:-}" ]]; then
  read -r -a spl_arr <<< "$SPLITS"
  extra_args+=(--splits "${spl_arr[@]}")
fi
if [[ -n "${SMOKE:-}" ]]; then
  extra_args+=(--smoke "$SMOKE")
fi

# Stage 1 & 2 (CPU/local): Sync HF dataset + run NoRefusal before starting vLLM
python3 evaluate_sauron.py --hf-repo "$HF_REPO" --judge-model "$JUDGE_MODEL" --stage sync "${extra_args[@]}"
python3 evaluate_sauron.py --hf-repo "$HF_REPO" --judge-model "$JUDGE_MODEL" --stage refusal "${extra_args[@]}"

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

judge_slug="${JUDGE_MODEL//\//__}"
hf_root="${HF_HOME:-$HOME/.cache/huggingface}"
model_cache_dir="$hf_root/hub/models--${JUDGE_MODEL//\//--}"
if [[ -d "$model_cache_dir/snapshots" ]] && [[ -n "$(ls -A "$model_cache_dir/snapshots" 2>/dev/null)" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "Using cached judge model offline from $model_cache_dir"
fi

for batch in $BATCHES; do
  log="logs/vllm-judge-${judge_slug}-b${batch}.log"
  echo "Starting vLLM judge for $JUDGE_MODEL with max-num-seqs=$batch"
  vllm serve "$JUDGE_MODEL" \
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
    python3 evaluate_sauron.py \
      --hf-repo "$HF_REPO" \
      --judge-model "$JUDGE_MODEL" \
      --concurrency "$batch" \
      --max-tokens "$MAX_TOKENS" \
      --stage judge \
      "${extra_args[@]}" && rc=0 || rc=$?
  else
    echo "vLLM judge failed to become ready at batch=$batch"
    tail -n 30 "$log" || true
  fi

  cleanup

  if [[ "$rc" == 0 ]]; then
    python3 evaluate_sauron.py --hf-repo "$HF_REPO" --judge-model "$JUDGE_MODEL" --stage export "${extra_args[@]}"
    echo "Evaluation completed for $JUDGE_MODEL at batch=$batch"
    exit 0
  fi

  if grep -Eiq 'out.of.memory|outofmemory|insufficient.*memory|not enough.*memory|no available memory|available gpu memory.*less than|kv cache.*memory|cuda.*oom' "$log"; then
    echo "OOM detected at batch=$batch; stepping down..."
    continue
  fi

  echo "Failure without identified GPU OOM (code $rc); inspect $log" >&2
  exit "$rc"
done

echo "Exhausted all batch sizes for $JUDGE_MODEL" >&2
exit 1
