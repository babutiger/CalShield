#!/bin/bash
# The built-in defenses comparison addition: AgentDojo's tool_filter defense is implemented upstream only for OpenAI models
# (its upstream constructor raises "Tool filter is only supported for OpenAI models"), so it is re-implemented for the
# local agent model as defense tool_filter_local (LocalToolFilter in builtin_defenses_rollouts.py) and run on the same
# fixed 600-attempt subset.  Run after the built-in defense arms.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# final-rule labels for the last built-in defense arm
PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py runs/builtin_defenses_subset1/repeat_user_prompt/episodes runs/builtin_defenses_subset1/repeat_user_prompt/shared runs/builtin_defenses_subset1/repeat_user_prompt/labels_normalized.jsonl
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
defense=tool_filter_local
S=$R/runs/builtin_defenses_subset1/$defense; mkdir -p $S/episodes $S/shared $S/manifests
pids=()
for w in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES="" $PY scripts/builtin_defenses_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl --shared-dir $S/shared \
    --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b \
    --agent-port 18200 --tokenizer-python $PY --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
    --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_subset1/subset_600.json --defense $defense > logs/builtin_defenses_${defense}_w$w.log 2>&1 &
  pids+=($!)
done
fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
echo "built-in defenses comparison $defense finished fail=$fail $(date)"
bash scripts/agent_server.sh stop
PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl
echo "tool-filter arm DONE $(date)"
