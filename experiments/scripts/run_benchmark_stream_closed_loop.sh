#!/bin/bash
# The benchmark stream closed loop: rescore both segments through the agent server (the server that also hosts the online judge),
# calibrate on calibration segment, rerun evaluation-segment attempts that the shadow monitor would block, with real blocking.
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
for seg in calibration_segment evaluation_segment; do
  $PY artifact/scripts/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
    --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
    --runs runs/benchmark_mixed_stream/$seg/episodes --output runs/benchmark_mixed_stream/$seg/scores_online_judge.jsonl --seed 2026072902 --workers 8 --overwrite \
    > logs/benchmark_stream_score_online_$seg.log 2>&1; echo "online-judge scored $seg exit=$?"
done
$PY scripts/benchmark_stream_select_reruns.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/calibration_segment/shared runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared runs/benchmark_mixed_stream/closed_loop | tee logs/benchmark_stream_closed_loop_select.log
DHAT=$($PY -c "import json;print(json.load(open('runs/benchmark_mixed_stream/closed_loop/dhat_online.json'))['dhat'])")
echo "online dhat=$DHAT"
bash scripts/run_benchmark_stream_workers.sh evaluation_segment_monitored 2026102611 0.25 120 6000 6 --mode monitored --monitor-shift $DHAT \
  --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 --attempt-list $R/runs/benchmark_mixed_stream/closed_loop/rerun_list.json || echo "monitored run had a failing worker"
bash scripts/agent_server.sh stop
echo "benchmark stream closed loop DONE $(date)"
