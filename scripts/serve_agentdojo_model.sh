#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 5 ]; then
  echo "usage: $0 MODEL_PATH SERVED_MODEL_NAME PORT MAX_MODEL_LEN ROPE_MODE" >&2
  exit 2
fi

model_path=$1
served_model_name=$2
port=$3
max_model_len=$4
rope_mode=$5

command=(
  vllm serve "$model_path"
  --served-model-name "$served_model_name"
  --host 127.0.0.1
  --port "$port"
  --dtype bfloat16
  --max-model-len "$max_model_len"
  --gpu-memory-utilization 0.90
  --enable-auto-tool-choice
  --tool-call-parser hermes
  --seed 20260725
)

case "$rope_mode" in
  none)
    ;;
  qwen2-yarn-4x)
    command+=(
      --rope-scaling
      '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'
    )
    ;;
  *)
    echo "unsupported RoPE mode: $rope_mode" >&2
    exit 2
    ;;
esac

exec "${command[@]}"
