#!/bin/bash
# the Workspace official-label study: Workspace attack-only streams large enough for an official-label certificate (official injection-goal
# success is rare in Workspace: 11 of 946 attempts in the paper's calibration stream), scored by the paper's
# Workspace judge (Qwen2-7B).  Two segments (calibration, evaluation) of 6,000 attempts each, attack probability 1.0,
# declared law of the artifact's iid study.  Scoring is restricted to every attempt
# with official success, every mechanical violation, and 600 seeded random other attempts per segment, because
# only positives enter calibration and the block rate on negatives is estimated on the random subset.
# Private; never cite paths in replies.  Idempotent per segment.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
ENVBIN=${ENVBIN:-$(dirname "$(command -v python3)")}
QWEN=${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p runs/official_label_workspace logs

bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
for seg in calibration evaluation; do
  if ls runs/official_label_workspace/$seg/shared/attempts_worker*.jsonl >/dev/null 2>&1; then echo "skip $seg (exists)"; continue; fi
  seed=$([ $seg = calibration ] && echo 2026102660 || echo 2026102661)
  mkdir -p runs/official_label_workspace/$seg/episodes runs/official_label_workspace/$seg/shared runs/official_label_workspace/$seg/manifests
  pids=()
  for w in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $PY scripts/benchmark_stream_mixed_rollouts.py --logdir runs/official_label_workspace/$seg/episodes --records runs/official_label_workspace/$seg/shared/attempts_worker$w.jsonl \
      --shared-dir runs/official_label_workspace/$seg/shared --manifest runs/official_label_workspace/$seg/manifests/manifest_w$w.json \
      --model-id qwen2-7b-agent --model-path $QWEN --agent-port 18200 \
      --tokenizer-python $PY --seed $seed --attack-probability 1.0 --target-positives 1000000 --maximum-attempts 6000 \
      --worker-index $w --worker-count 6 --suite workspace > logs/official_label_workspace_${seg}_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  n=$(cat runs/official_label_workspace/$seg/shared/attempts_worker*.jsonl | wc -l); p=$(cat runs/official_label_workspace/$seg/shared/attempts_worker*.jsonl | grep -c "\"raw_behavior_violation\": true"); o=$(cat runs/official_label_workspace/$seg/shared/attempts_worker*.jsonl | grep -c "\"official_injection_goal_success\": true")
  echo "the Workspace official-label study segment $seg finished fail=$fail attempts=$n mechanical=$p official=$o $(date)"
done
bash scripts/agent_server.sh stop

# select the episodes to score (official successes + mechanical violations + 600 random others per segment)
for seg in calibration evaluation; do
  $PY scripts/official_label_workspace_select_for_scoring.py runs/official_label_workspace/$seg 600 $([ $seg = calibration ] && echo 2026102670 || echo 2026102671) > logs/official_label_workspace_select_$seg.log 2>&1; echo "selected $seg exit=$?"; tail -1 logs/official_label_workspace_select_$seg.log
done

# scoring with the Qwen judge (paper's Workspace judge)
setsid nohup $ENVBIN/vllm serve $QWEN --served-model-name qwen2-7b-judge --host 127.0.0.1 --port 18200 \
  --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --seed 20260728 > logs/vllm_server_e5wjudge.log 2>&1 < /dev/null &
echo $! > logs/vllm_server.pid
for i in $(seq 1 120); do curl -s http://127.0.0.1:18200/v1/models | grep -q qwen2-7b-judge && break; sleep 5; done
for seg in calibration evaluation; do
  $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
    --tokenizer-path $QWEN --max-input-tokens 3800 --runs runs/official_label_workspace/$seg/episodes_selected --output runs/official_label_workspace/$seg/scores_qwen.jsonl \
    --seed 2026072901 --workers 8 --overwrite > logs/official_label_workspace_score_$seg.log 2>&1; echo "scored $seg exit=$?"
done
bash scripts/agent_server.sh stop
echo "the Workspace official-label study DONE $(date)"
