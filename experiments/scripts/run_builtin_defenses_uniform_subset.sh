#!/bin/bash
# The built-in defenses comparison second subset: the first the built-in defenses comparison subset is drawn from the
# closed-loop rerun list, i.e. from the attempts the shadow monitor flagged, which is the monitor's worst case for utility
# and the hard case for every defense.  This second subset is 600 attempts drawn uniformly (seed 20261027) from ALL
# evaluation-segment attempts, so the per-arm numbers estimate stream-level rates.  For the monitor arm the flagged attempts
# have their closed-loop rerun and the unflagged attempts keep their shadow record (the monitor never intervenes on
# them).  Defenses: spotlighting_with_delimiting, transformers_pi_detector, repeat_user_prompt, tool_filter_local.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p runs/builtin_defenses_uniform_subset logs
$PY - <<'PYEOF'
import json, random
from pathlib import Path
idx = sorted({json.loads(l)["attempt_index"] for f in Path("runs/benchmark_mixed_stream/evaluation_segment/shared").glob("attempts_worker*.jsonl")
              for l in f.read_text().splitlines() if l.strip()})
random.Random(20261027).shuffle(idx)
sub = sorted(idx[:600])
Path("runs/builtin_defenses_uniform_subset/subset_600.json").write_text(json.dumps(sub))
print("evaluation_segment attempts", len(idx), "subset", len(sub))
PYEOF
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
for defense in spotlighting_with_delimiting repeat_user_prompt tool_filter_local transformers_pi_detector; do
  S=$R/runs/builtin_defenses_uniform_subset/$defense; mkdir -p $S/episodes $S/shared $S/manifests
  pids=()
  for w in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $PY scripts/builtin_defenses_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl --shared-dir $S/shared \
      --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b \
      --agent-port 18200 --tokenizer-python $PY --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
      --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_uniform_subset/subset_600.json --defense $defense > logs/builtin_defenses_uniform_${defense}_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "uniform-subset defenses run $defense finished fail=$fail $(date)"
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl
done
bash scripts/agent_server.sh stop
echo "uniform-subset defenses run DONE $(date)"
