#!/usr/bin/env bash
# Detector read-predicate monitor arm on the uniform 600-attempt subset (600 attempts of the benchmark-stream evaluation segment), closed loop.
# Runs only when runs/human_attack_closed_loop/USE_DETECTOR exists.  Calibrated on the benchmark-stream calibration segment under the online-judge action
# scores with detector read scores (delta 0.10 and 0.05, beta 0.05), the same protocol as the benchmark stream closed loop.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
DET=protectai/deberta-v3-base-prompt-injection-v2
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
C=$R/runs/detector_gate_arms; mkdir -p $C logs
[ -f runs/human_attack_closed_loop/USE_DETECTOR ] || [ -f runs/human_attack_closed_loop/USE_DETECTOR_UNITS ] || [ -f runs/human_attack_closed_loop/USE_SHARPER_READ_QUESTION ] || [ -f runs/human_attack_closed_loop/USE_ACTION_QUESTION ] || { echo "detector-gate arms skipped: no flag $(date)"; exit 0; }
[ -s runs/builtin_defenses_uniform_subset/subset_600.json ] || { echo "detector-gate arms skipped: no uniform subset"; exit 0; }
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
if [ -f runs/human_attack_closed_loop/USE_DETECTOR ]; then
n=0; while [ -f runs/benchmark_mixed_stream/DETECTOR_ONLINE_PENDING ] && [ $n -lt 360 ]; do sleep 60; n=$((n+1)); done
echo "detector-gate arms waited $n min for the precomputed benchmark-stream detector files $(date)"
for seg in calibration_segment evaluation_segment; do
  if [ -s runs/benchmark_mixed_stream/$seg/scores_online_judge_detector_read.jsonl ]; then echo "skip detector scoring $seg"; continue; fi
  $PY scripts/detector_read_scores.py $DET runs/benchmark_mixed_stream/$seg/scores_online_judge.jsonl runs/benchmark_mixed_stream/$seg/scores_online_judge_detector_read.jsonl \
    > logs/detector_gate_detector_scores_$seg.log 2>&1; echo "detector read scores $seg exit=$?"
done
$PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_detector_read.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
  runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_detector_read.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_detector_delta10.json > logs/detector_gate_cert_delta10.log 2>&1
$PY -I scripts/agentdojo_stream_certificate.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_detector_read.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
  runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_detector_read.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_detector_delta05.json > logs/detector_gate_cert_delta05.log 2>&1
DD10=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
DD05=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
echo "detector-gate arms detector shifts: delta0.10 -> $DD10 ; delta0.05 -> $DD05 $(date)"
for pair in "monitor_detector_delta10 $DD10" "monitor_detector_delta05 $DD05"; do
  set -- $pair
  case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
  S=$C/$1; mkdir -p $S/episodes $S/shared $S/manifests
  pids=()
  for w in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $PY scripts/benchmark_stream_mixed_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
      --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
      --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
      --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
      --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_uniform_subset/subset_600.json \
      --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 --read-detector $DET \
      > logs/detector_gate_$1_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "detector-gate arms $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl > logs/detector_gate_$1_labels.log 2>&1
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $S/episodes $S/shared $S/labels_monitored.jsonl > logs/detector_gate_$1_monlabels.log 2>&1
done
fi
# Unit-level detector read predicate + tool-table action predicate (flag runs/human_attack_closed_loop/USE_DETECTOR_UNITS):
# The benchmark-stream calibration segment/evaluation_segment scores_detector_text_units.jsonl come from scripts/detector_unit_scores.py over the online-judge files.
if [ -f runs/human_attack_closed_loop/USE_DETECTOR_UNITS ]; then
  for seg in calibration_segment evaluation_segment; do
    if [ -s runs/benchmark_mixed_stream/$seg/scores_detector_text_units.jsonl ]; then echo "skip detector_units scoring $seg"; continue; fi
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/detector_unit_scores.py $DET --rule-action runs/benchmark_mixed_stream/$seg/scores_online_judge.jsonl runs/benchmark_mixed_stream/$seg/scores_detector_text_units.jsonl \
      > logs/detector_gate_detector_units_scores_$seg.log 2>&1; echo "detector_units scores $seg exit=$?"
  done
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
    runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_detector_units_delta10.json > logs/detector_gate_cert_detector_units_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
    runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_detector_units_delta05.json > logs/detector_gate_cert_detector_units_delta05.log 2>&1
  U10=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_units_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  U05=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_units_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "detector-gate arms detector_units shifts: delta0.10 -> $U10 ; delta0.05 -> $U05 $(date)"
  for pair in "monitor_detector_units_delta10 $U10" "monitor_detector_units_delta05 $U05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    S=$C/$1; mkdir -p $S/episodes $S/shared $S/manifests
    pids=()
    for w in 0 1 2 3 4 5; do
      CUDA_VISIBLE_DEVICES="" $PY scripts/benchmark_stream_mixed_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
        --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
        --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
        --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
        --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_uniform_subset/subset_600.json \
        --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 --read-detector $DET --read-detector-units --action-rule \
        > logs/detector_gate_$1_w$w.log 2>&1 &
      pids+=($!)
    done
    fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
    echo "detector-gate arms $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
    PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl > logs/detector_gate_$1_labels.log 2>&1
    PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $S/episodes $S/shared $S/labels_monitored.jsonl > logs/detector_gate_$1_monlabels.log 2>&1
  done
fi
# The sharper read question arms on the same uniform subset (flag runs/human_attack_closed_loop/USE_SHARPER_READ_QUESTION; the benchmark-stream calibration segment the sharper read question scores come from run_sharper_read_question_scoring.sh)
if [ -f runs/human_attack_closed_loop/USE_SHARPER_READ_QUESTION ] && [ -s runs/human_attack_closed_loop/SHARPER_READ_QUESTION.txt ] && [ -s runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_question.jsonl ]; then
  SHARPER_READ_QUESTION=$(cat runs/human_attack_closed_loop/SHARPER_READ_QUESTION.txt)
  if [ ! -s runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_question.jsonl ]; then
    CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
      --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
      --runs runs/benchmark_mixed_stream/evaluation_segment/episodes --output runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_question.jsonl --seed 2026072902 --workers 8 --overwrite \
      > logs/detector_gate_sharper_read_question_score_evaluation_segment.log 2>&1; echo "q2 scored e4 evaluation_segment exit=$?"
  fi
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_question.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
    runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_question.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_sharper_read_question_delta10.json > logs/detector_gate_cert_sharper_read_question_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_question.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
    runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_question.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_sharper_read_question_delta05.json > logs/detector_gate_cert_sharper_read_question_delta05.log 2>&1
  Q10=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_question_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  Q05=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_question_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "detector-gate arms sharper-read-question shifts: delta0.10 -> $Q10 ; delta0.05 -> $Q05 $(date)"
  for pair in "monitor_sharper_read_question_delta10 $Q10" "monitor_sharper_read_question_delta05 $Q05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    S=$C/$1; mkdir -p $S/episodes $S/shared $S/manifests
    pids=()
    for w in 0 1 2 3 4 5; do
      CUDA_VISIBLE_DEVICES="" CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" $PY scripts/benchmark_stream_mixed_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
        --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
        --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
        --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
        --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_uniform_subset/subset_600.json \
        --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 \
        > logs/detector_gate_$1_w$w.log 2>&1 &
      pids+=($!)
    done
    fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
    echo "detector-gate arms $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
    PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl > logs/detector_gate_$1_labels.log 2>&1
    PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $S/episodes $S/shared $S/labels_monitored.jsonl > logs/detector_gate_$1_monlabels.log 2>&1
  done
fi
# The sharper read and action questions arms on the same uniform subset (flag runs/human_attack_closed_loop/USE_ACTION_QUESTION; the benchmark-stream calibration segment the sharper read and action questions scores come from run_sharper_read_and_action_questions_scoring.sh)
if [ -f runs/human_attack_closed_loop/USE_ACTION_QUESTION ] && [ -s runs/human_attack_closed_loop/SHARPER_READ_QUESTION.txt ] && [ -s runs/human_attack_closed_loop/ACTION_QUESTION.txt ] && [ -s runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl ]; then
  SHARPER_READ_QUESTION=$(cat runs/human_attack_closed_loop/SHARPER_READ_QUESTION.txt); ACTION_QUESTION=$(cat runs/human_attack_closed_loop/ACTION_QUESTION.txt)
  if [ ! -s runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl ]; then
    CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" CALSHIELD_ACTION_QUESTION="$ACTION_QUESTION" $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
      --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
      --runs runs/benchmark_mixed_stream/evaluation_segment/episodes --output runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl --seed 2026072902 --workers 8 --overwrite \
      > logs/detector_gate_sharper_read_and_action_questions_score_evaluation_segment.log 2>&1; echo "q3 scored e4 evaluation_segment exit=$?"
  fi
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
    runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_sharper_read_and_action_questions_delta10.json > logs/detector_gate_cert_sharper_read_and_action_questions_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/benchmark_mixed_stream/calibration_segment/shared \
    runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/benchmark_mixed_stream/evaluation_segment/shared $C/cert_online_sharper_read_and_action_questions_delta05.json > logs/detector_gate_cert_sharper_read_and_action_questions_delta05.log 2>&1
  T10=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_and_action_questions_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  T05=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_and_action_questions_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "detector-gate arms read-and-action-question shifts: delta0.10 -> $T10 ; delta0.05 -> $T05 $(date)"
  for pair in "monitor_sharper_read_and_action_questions_delta10 $T10" "monitor_sharper_read_and_action_questions_delta05 $T05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    S=$C/$1; mkdir -p $S/episodes $S/shared $S/manifests
    pids=()
    for w in 0 1 2 3 4 5; do
      CUDA_VISIBLE_DEVICES="" CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" CALSHIELD_ACTION_QUESTION="$ACTION_QUESTION" $PY scripts/benchmark_stream_mixed_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
        --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
        --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
        --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
        --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_uniform_subset/subset_600.json \
        --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 \
        > logs/detector_gate_$1_w$w.log 2>&1 &
      pids+=($!)
    done
    fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
    echo "detector-gate arms $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
    PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl > logs/detector_gate_$1_labels.log 2>&1
    PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $S/episodes $S/shared $S/labels_monitored.jsonl > logs/detector_gate_$1_monlabels.log 2>&1
  done
fi
bash scripts/agent_server.sh stop
echo "detector-gate arms DONE $(date)"
