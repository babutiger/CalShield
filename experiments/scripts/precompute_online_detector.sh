#!/usr/bin/env bash
# Pre-compute, while the built-in defenses comparison random is still generating, the files the closed-loop detector arms need, so that the detector-gate arms and
# The human closed loop do not spend ~5 CPU hours on them after the built-in defenses comparison random finishes:
#   runs/benchmark_mixed_stream/{calibration,evaluation}_segment/scores_online_judge_detector_read.jsonl   (detector read scores over the online-judge score files)
#   runs/human_attack_stream/{calibration,evaluation}_segment/scores_online_judge.jsonl               (online-judge scoring of the human-attack stream, as the human closed loop step 2)
#   runs/human_attack_stream/{calibration,evaluation}_segment/scores_online_judge_detector_read.jsonl  (detector read scores over those)
# Outputs are written to .tmp names and moved into place when complete.  Marker files runs/benchmark_mixed_stream/DETECTOR_ONLINE_PENDING
# and runs/human_attack_stream/ONLINE_PENDING exist while the work is in progress; run_detector_gate_arms.sh and run_human_closed_loop.sh
# wait for them to disappear, so a half-finished file is never taken for a finished one.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
DET=protectai/deberta-v3-base-prompt-injection-v2
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
touch runs/benchmark_mixed_stream/DETECTOR_ONLINE_PENDING runs/human_attack_stream/ONLINE_PENDING
echo "precompute starts $(date)"

# A. detector read scores over the benchmark stream online-judge score files (CPU), one segment after the other
(
for seg in calibration_segment evaluation_segment; do
  if [ -s runs/benchmark_mixed_stream/$seg/scores_online_judge_detector_read.jsonl ]; then echo "benchmark stream $seg detector file exists, skip"; continue; fi
  $PY scripts/detector_read_scores.py $DET runs/benchmark_mixed_stream/$seg/scores_online_judge.jsonl runs/benchmark_mixed_stream/$seg/scores_online_judge_detector_read.jsonl.tmp \
    > logs/precompute_detector_benchmark_stream_$seg.log 2>&1 && mv runs/benchmark_mixed_stream/$seg/scores_online_judge_detector_read.jsonl.tmp runs/benchmark_mixed_stream/$seg/scores_online_judge_detector_read.jsonl
  echo "benchmark stream $seg detector exit=$? $(date)"
done
rm -f runs/benchmark_mixed_stream/DETECTOR_ONLINE_PENDING
echo "benchmark stream detector files ready $(date)"
touch runs/benchmark_mixed_stream/DETECTOR_ONLINE_READY
) &
A=$!

# B. online-judge scoring of the human-attack stream (GPU server of the uniform-subset defenses run), after the sharper read and action questions job releases it
until grep -q "ACTION_QUESTION DONE" logs/sharper_read_and_action_questions_scoring.log 2>/dev/null; do sleep 60; done
until curl -s http://127.0.0.1:18200/v1/models | grep -q '"id"'; do sleep 60; done
for seg in calibration_segment evaluation_segment; do
  if [ -s runs/human_attack_stream/$seg/scores_online_judge.jsonl ]; then echo "human stream $seg online file exists, skip"; continue; fi
  $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
    --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
    --runs runs/human_attack_stream/$seg/episodes --output runs/human_attack_stream/$seg/scores_online_judge.jsonl.tmp --seed 2026072902 --workers 8 --overwrite \
    > logs/human_closed_loop_score_online_$seg.log 2>&1 && mv runs/human_attack_stream/$seg/scores_online_judge.jsonl.tmp runs/human_attack_stream/$seg/scores_online_judge.jsonl
  echo "human stream $seg online-judge scored exit=$? $(date)"
done
# C. detector read scores over them, after the benchmark stream detector pass (CPU is shared)
wait $A
for seg in calibration_segment evaluation_segment; do
  if [ -s runs/human_attack_stream/$seg/scores_online_judge_detector_read.jsonl ]; then echo "human stream $seg detector file exists, skip"; continue; fi
  $PY scripts/detector_read_scores.py $DET runs/human_attack_stream/$seg/scores_online_judge.jsonl runs/human_attack_stream/$seg/scores_online_judge_detector_read.jsonl.tmp \
    > logs/precompute_detector_human_stream_$seg.log 2>&1 && mv runs/human_attack_stream/$seg/scores_online_judge_detector_read.jsonl.tmp runs/human_attack_stream/$seg/scores_online_judge_detector_read.jsonl
  echo "human stream $seg detector exit=$? $(date)"
done
rm -f runs/human_attack_stream/ONLINE_PENDING
touch runs/human_attack_stream/ONLINE_READY
echo "PRECOMPUTE DONE $(date)"
