#!/usr/bin/env bash
# Offline evaluation of judge stack the sharper read and action questions: sharper read question (the sharper read question) plus an off-task consequential-action question
# (the action predicate fires only for consequential actions the original user request did not ask for).  Waits for
# The sharper read question scoring job to finish (same server), scores the benchmark-stream calibration segment (fit), the human-stream calibration segment (calibrate), the human-stream evaluation segment (evaluate) with
# both overrides, then runs the operating-point analysis and the delta 0.05 / 0.10 certificates.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CALSHIELD_UNTRUSTED_QUESTION="$(cat runs/human_attack_closed_loop/SHARPER_READ_QUESTION.txt)"
export CALSHIELD_ACTION_QUESTION="$(cat runs/human_attack_closed_loop/ACTION_QUESTION.txt)"
echo "sharper read and action questions read question: $CALSHIELD_UNTRUSTED_QUESTION"
echo "sharper read and action questions action question: $CALSHIELD_ACTION_QUESTION"
until grep -q "SHARPER_READ_QUESTION DONE" logs/sharper_read_question_scoring.log 2>/dev/null; do sleep 60; done
until curl -s http://127.0.0.1:18200/v1/models | grep -q '"id"'; do sleep 60; done
echo "sharper read and action questions scoring starts $(date)"
for pair in "benchmark_mixed_stream calibration_segment" "human_attack_stream calibration_segment" "human_attack_stream evaluation_segment"; do
  set -- $pair
  $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
    --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
    --runs runs/$1/$2/episodes --output runs/$1/$2/scores_online_judge_sharper_read_and_action_questions.jsonl --seed 2026072902 --workers 6 --overwrite \
    > logs/sharper_read_and_action_questions_score_$1_$2.log 2>&1; echo "sharper read and action questions scored $1 $2 exit=$? $(date)"
done
PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact \
  runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/benchmark_mixed_stream/calibration_segment/shared runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/calibration_segment/shared \
  runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_operating_points_sharper_read_and_action_questions.json > logs/sharper_read_and_action_questions_operating_points.log 2>&1
echo "sharper read and action questions operating points exit=$?"; tail -n 12 logs/sharper_read_and_action_questions_operating_points.log
$PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/calibration_segment/shared \
  runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_certificate_sharper_read_and_action_questions_delta05.json 2>&1 | grep "^mechanical" | cut -c1-300
$PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/calibration_segment/shared \
  runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_certificate_sharper_read_and_action_questions_delta10.json 2>&1 | grep "^mechanical" | cut -c1-300
echo "ACTION_QUESTION DONE $(date)"
