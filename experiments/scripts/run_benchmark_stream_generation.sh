#!/bin/bash
# The benchmark stream stream generation: mixed-traffic generation (two segments) with the agent server, then shadow scoring with the judge server.
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
bash scripts/run_benchmark_stream_workers.sh calibration_segment 2026102610 0.25 120 6000 6 || echo "calibration_segment had a failing worker"
bash scripts/run_benchmark_stream_workers.sh evaluation_segment 2026102611 0.25 120 6000 6 || echo "evaluation_segment had a failing worker"
bash scripts/agent_server.sh stop
bash scripts/agent_server.sh start-judge || { echo "judge server failed"; exit 1; }
for seg in calibration_segment evaluation_segment; do
  $PY artifact/scripts/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
    --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
    --runs runs/benchmark_mixed_stream/$seg/episodes --output runs/benchmark_mixed_stream/$seg/scores_paper_judge.jsonl --seed 2026072901 --workers 8 --overwrite \
    > logs/benchmark_stream_score_$seg.log 2>&1; echo "scored $seg exit=$?"
done
bash scripts/agent_server.sh stop
echo "benchmark stream PHASE1 DONE $(date)"
