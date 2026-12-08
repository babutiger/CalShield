#!/bin/bash
# The built-in defenses comparison: matched comparison on the same evaluation-segment attempts: AgentDojo built-in defenses (tool_filter, spotlighting)
# run on a fixed 600-attempt subset of the closed-loop rerun list, same seeds/draws as evaluation_segment.  Run after the benchmark-stream closed loop.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p runs/builtin_defenses_subset1 logs
$PY - <<'PYEOF'
import json, random
from pathlib import Path
lst = json.loads(Path("runs/benchmark_mixed_stream/closed_loop/rerun_list.json").read_text())
lst = sorted(int(i) for i in lst)
random.Random(20261026).shuffle(lst)
sub = sorted(lst[:600])
Path("runs/builtin_defenses_subset1/subset_600.json").write_text(json.dumps(sub))
print("rerun list", len(lst), "subset", len(sub))
PYEOF
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
for defense in tool_filter spotlighting_with_delimiting transformers_pi_detector repeat_user_prompt; do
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
done
bash scripts/agent_server.sh stop
echo "built-in defenses comparison DONE $(date)"
