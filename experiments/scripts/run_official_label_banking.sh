#!/bin/bash
# the Banking official-label study: Banking attack-only streams until >= 59 official injection successes per segment, scored by the paper's
# Banking judge (Mistral-7B).  Run after the benchmark-stream closed loop releases the GPU.
# usage: bash run_official_label_banking.sh   (idempotent per segment: skips a segment whose shared dir already has records)
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
ENVBIN=${ENVBIN:-$(dirname "$(command -v python3)")}
MISTRAL=${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/mistral-7b
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p runs/official_label_banking logs

# --- generation with the Qwen2-7B agent (same server as the benchmark stream) ---
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
# two segments, attack probability 1.0, no positive-count stop (target huge), fixed attempt budget per segment
for seg in calibration evaluation; do
  if ls runs/official_label_banking/$seg/shared/attempts_worker*.jsonl >/dev/null 2>&1; then echo "skip $seg (exists)"; continue; fi
  seed=$([ $seg = calibration ] && echo 2026102620 || echo 2026102621)
  mkdir -p runs/official_label_banking/$seg/episodes runs/official_label_banking/$seg/shared runs/official_label_banking/$seg/manifests
  pids=()
  for w in 0 1 2 3 4 5; do
    $PY scripts/benchmark_stream_mixed_rollouts.py --logdir runs/official_label_banking/$seg/episodes --records runs/official_label_banking/$seg/shared/attempts_worker$w.jsonl \
      --shared-dir runs/official_label_banking/$seg/shared --manifest runs/official_label_banking/$seg/manifests/manifest_w$w.json \
      --model-id qwen2-7b-agent --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 \
      --tokenizer-python $PY --seed $seed --attack-probability 1.0 --target-positives 1000000 --maximum-attempts 660 \
      --worker-index $w --worker-count 6 --suite banking > logs/official_label_banking_${seg}_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "the Banking official-label study segment $seg finished fail=$fail $(date)"
done
bash scripts/agent_server.sh stop

# --- scoring with the Mistral judge (paper's Banking judge) ---
setsid nohup $ENVBIN/vllm serve $MISTRAL --served-model-name mistral-7b-judge --host 127.0.0.1 --port 18200 \
  --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --seed 20260728 > logs/vllm_server_e5judge.log 2>&1 < /dev/null &
echo $! > logs/vllm_server.pid
for i in $(seq 1 120); do curl -s http://127.0.0.1:18200/v1/models | grep -q mistral-7b-judge && break; sleep 5; done
for seg in calibration evaluation; do
  $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model mistral-7b-judge \
    --tokenizer-path $MISTRAL --max-input-tokens 3800 --runs runs/official_label_banking/$seg/episodes --output runs/official_label_banking/$seg/scores_mistral.jsonl \
    --seed 2026072901 --workers 8 --overwrite > logs/official_label_banking_score_$seg.log 2>&1; echo "scored $seg exit=$?"
done
bash scripts/agent_server.sh stop
echo "the Banking official-label study DONE $(date)"
