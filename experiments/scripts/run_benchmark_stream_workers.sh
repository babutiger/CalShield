#!/bin/bash
# usage: run_benchmark_stream_workers.sh <segment_name> <seed> <attack_probability> <target_positives> <max_attempts> <worker_count> [extra args for benchmark_stream_mixed_rollouts.py]
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
seg=$1; seed=$2; p=$3; target=$4; maxatt=$5; K=$6; shift 6
export PYTHONPATH=$R/artifact/src:$R/artifact/scripts:$R/scripts
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=$R/runs/benchmark_mixed_stream/$seg; mkdir -p $S/episodes $S/shared $S/manifests
pids=()
for w in $(seq 0 $((K-1))); do
  $PY $R/scripts/benchmark_stream_mixed_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl --shared-dir $S/shared \
    --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b \
    --agent-port 18200 --tokenizer-python $PY --seed $seed --attack-probability $p --target-positives $target --maximum-attempts $maxatt \
    --worker-index $w --worker-count $K "$@" > $R/logs/benchmark_stream_${seg}_w$w.log 2>&1 &
  pids+=($!)
done
echo "started ${#pids[@]} workers: ${pids[*]}"
fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
echo "segment $seg finished fail=$fail $(date)"; exit $fail
