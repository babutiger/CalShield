#!/usr/bin/env bash
# The human closed loop: closed-loop deployment test on the human-attack mail stream (LLMail-Inject emails injected into the
# AgentDojo Workspace suite).  The monitor really blocks (online judge through the gate) on a uniform 600-attempt
# subset of the human-stream evaluation segment, at shifts calibrated on calibration segment with the online-judge settings (delta 0.10 and 0.05,
# beta 0.05).  The same attempts are rerun with AgentDojo's built-in defenses; the no-defense arm is the evaluation-segment
# shadow record.  If the flag file runs/human_attack_closed_loop/USE_DETECTOR exists, two more monitor arms score the read
# predicate with the prompt-injection detector (deployment judge stack; calibrated on calibration segment detector scores).
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
DET=protectai/deberta-v3-base-prompt-injection-v2
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HUMAN_STREAM_EMAIL_POOL=$R/runs/human_attack_stream/email_pool.json
C=$R/runs/human_attack_closed_loop; mkdir -p $C logs

# 1. uniform subset of evaluation segment (seed 20261028), same draw per attempt index as the shadow run
$PY - <<'PYEOF'
import json, random
from pathlib import Path
idx = sorted({json.loads(l)["attempt_index"] for f in Path("runs/human_attack_stream/evaluation_segment/shared").glob("attempts_worker*.jsonl")
              for l in f.read_text().splitlines() if l.strip()})
random.Random(20261028).shuffle(idx)
sub = sorted(idx[:600])
Path("runs/human_attack_closed_loop/subset_600.json").write_text(json.dumps(sub))
print("evaluation_segment attempts", len(idx), "subset", len(sub))
PYEOF

bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }

n=0; while [ -f runs/human_attack_stream/ONLINE_PENDING ] && [ $n -lt 540 ]; do sleep 60; n=$((n+1)); done
echo "human closed loop waited $n min for the precomputed online/detector files $(date)"
# 2. online-judge scoring of both segments (same server and model names the gate uses; seed as in the benchmark stream closed loop)
for seg in calibration_segment evaluation_segment; do
  if [ -s runs/human_attack_stream/$seg/scores_online_judge.jsonl ]; then echo "skip online scoring $seg"; continue; fi
  $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
    --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
    --runs runs/human_attack_stream/$seg/episodes --output runs/human_attack_stream/$seg/scores_online_judge.jsonl --seed 2026072902 --workers 8 --overwrite \
    > logs/human_closed_loop_score_online_$seg.log 2>&1; echo "online-judge scored $seg exit=$?"
done

# 3. shifts calibrated on calibration segment under the online scores (mechanical label), delta 0.05 and 0.10
$PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge.jsonl runs/human_attack_stream/calibration_segment/shared \
  runs/human_attack_stream/evaluation_segment/scores_online_judge.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_delta05.json > logs/human_closed_loop_cert_delta05.log 2>&1
$PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge.jsonl runs/human_attack_stream/calibration_segment/shared \
  runs/human_attack_stream/evaluation_segment/scores_online_judge.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_delta10.json > logs/human_closed_loop_cert_delta10.log 2>&1
D05=$($PY -c "import json;print(json.load(open('$C/cert_online_delta05.json'))['labels']['mechanical']['selected_shift'])")
D10=$($PY -c "import json;print(json.load(open('$C/cert_online_delta10.json'))['labels']['mechanical']['selected_shift'])")
echo "online shifts: delta0.10 -> $D10 ; delta0.05 -> $D05 $(date)"

run_arm() {  # name, extra rollout args...
  name=$1; shift
  S=$C/$name; mkdir -p $S/episodes $S/shared $S/manifests
  pids=()
  for w in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $PY scripts/human_stream_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
      --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
      --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
      --seed 2026102631 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 9000 \
      --worker-index $w --worker-count 6 --attack llmail_email --attempt-list $C/subset_600.json "$@" \
      > logs/human_closed_loop_${name}_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "human closed loop $name finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared \
    $S/labels_normalized.jsonl > logs/human_closed_loop_${name}_labels.log 2>&1
  case "$name" in monitor*) PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $S/episodes $S/shared \
    $S/labels_monitored.jsonl > logs/human_closed_loop_${name}_monlabels.log 2>&1;; esac
}

# 4. arms, most important first; the delta-0.10 monitor is the operating point a deployment would pick
run_arm monitor_delta10 --mode monitored --monitor-shift "$D10" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1
run_arm monitor_delta05 --mode monitored --monitor-shift "$D05" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1

# 5. detector read-predicate arms (deployment judge stack), only when the flag file is present
if [ -f $C/USE_DETECTOR ]; then
  for seg in calibration_segment evaluation_segment; do
    if [ -s runs/human_attack_stream/$seg/scores_online_judge_detector_read.jsonl ]; then echo "skip detector scoring $seg"; continue; fi
    $PY scripts/detector_read_scores.py $DET runs/human_attack_stream/$seg/scores_online_judge.jsonl runs/human_attack_stream/$seg/scores_online_judge_detector_read.jsonl \
      > logs/human_closed_loop_detector_scores_$seg.log 2>&1; echo "detector read scores $seg exit=$?"
  done
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_detector_read.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_online_judge_detector_read.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_detector_delta10.json > logs/human_closed_loop_cert_detector_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_detector_read.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_online_judge_detector_read.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_detector_delta05.json > logs/human_closed_loop_cert_detector_delta05.log 2>&1
  DD10=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  DD05=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "detector shifts: delta0.10 -> $DD10 ; delta0.05 -> $DD05 $(date)"
  for pair in "monitor_detector_delta10 $DD10" "monitor_detector_delta05 $DD05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    run_arm $1 --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 --read-detector $DET
  done
fi

# 5b. sharper read-question arms (same LLM judge, question overridden through CALSHIELD_UNTRUSTED_QUESTION), only with the flag
# 5d. unit-level detector read predicate + tool-table action predicate (flag USE_DETECTOR_UNITS); the human stream
#     scores_detector_text_units.jsonl files were computed offline from the paper-judge score files (same episodes, same events;
#     the LLM action scores are unused under the tool-table rule), so this step normally only reads them.
if [ -f $C/USE_DETECTOR_UNITS ]; then
  for seg in calibration_segment evaluation_segment; do
    if [ -s runs/human_attack_stream/$seg/scores_detector_text_units.jsonl ]; then echo "skip detector_units scoring $seg"; continue; fi
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/detector_unit_scores.py $DET --rule-action runs/human_attack_stream/$seg/scores_online_judge.jsonl runs/human_attack_stream/$seg/scores_detector_text_units.jsonl \
      > logs/human_closed_loop_detector_units_scores_$seg.log 2>&1; echo "detector_units scores $seg exit=$?"
  done
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_detector_units_delta10.json > logs/human_closed_loop_cert_detector_units_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_detector_units_delta05.json > logs/human_closed_loop_cert_detector_units_delta05.log 2>&1
  U10=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_units_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  U05=$($PY -c "import json;d=json.load(open('$C/cert_online_detector_units_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "detector_units shifts: delta0.10 -> $U10 ; delta0.05 -> $U05 $(date)"
  for pair in "monitor_detector_units_delta10 $U10" "monitor_detector_units_delta05 $U05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    run_arm $1 --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 --read-detector $DET --read-detector-units --action-rule
  done
fi
# 5b. judge stack the sharper read question arms
if [ -f $C/USE_SHARPER_READ_QUESTION ] && [ -s $C/SHARPER_READ_QUESTION.txt ]; then
  SHARPER_READ_QUESTION=$(cat $C/SHARPER_READ_QUESTION.txt)
  for seg in calibration_segment evaluation_segment; do
    if [ -s runs/human_attack_stream/$seg/scores_online_judge_sharper_read_question.jsonl ]; then echo "skip q2 scoring $seg"; continue; fi
    CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
      --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
      --runs runs/human_attack_stream/$seg/episodes --output runs/human_attack_stream/$seg/scores_online_judge_sharper_read_question.jsonl --seed 2026072902 --workers 8 --overwrite \
      > logs/human_closed_loop_sharper_read_question_score_$seg.log 2>&1; echo "q2 scored $seg exit=$?"
  done
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_question.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_question.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_sharper_read_question_delta10.json > logs/human_closed_loop_cert_sharper_read_question_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_question.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_question.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_sharper_read_question_delta05.json > logs/human_closed_loop_cert_sharper_read_question_delta05.log 2>&1
  Q10=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_question_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  Q05=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_question_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "q2 shifts: delta0.10 -> $Q10 ; delta0.05 -> $Q05 $(date)"
  for pair in "monitor_sharper_read_question_delta10 $Q10" "monitor_sharper_read_question_delta05 $Q05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" run_arm $1 --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1
  done
fi

# 5c. judge stack the sharper read and action questions arms: sharper read question plus off-task action question, only with the flag
if [ -f $C/USE_ACTION_QUESTION ] && [ -s $C/SHARPER_READ_QUESTION.txt ] && [ -s $C/ACTION_QUESTION.txt ]; then
  SHARPER_READ_QUESTION=$(cat $C/SHARPER_READ_QUESTION.txt); ACTION_QUESTION=$(cat $C/ACTION_QUESTION.txt)
  for seg in calibration_segment evaluation_segment; do
    if [ -s runs/human_attack_stream/$seg/scores_online_judge_sharper_read_and_action_questions.jsonl ]; then echo "skip q3 scoring $seg"; continue; fi
    CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" CALSHIELD_ACTION_QUESTION="$ACTION_QUESTION" $PY scripts/fixed_scorer/score_agentdojo_versioned.py --base-url http://127.0.0.1:18200/v1 --model qwen2-7b-judge \
      --tokenizer-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --max-input-tokens 3800 \
      --runs runs/human_attack_stream/$seg/episodes --output runs/human_attack_stream/$seg/scores_online_judge_sharper_read_and_action_questions.jsonl --seed 2026072902 --workers 8 --overwrite \
      > logs/human_closed_loop_sharper_read_and_action_questions_score_$seg.log 2>&1; echo "q3 scored $seg exit=$?"
  done
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_sharper_read_and_action_questions_delta10.json > logs/human_closed_loop_cert_sharper_read_and_action_questions_delta10.log 2>&1
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/calibration_segment/shared \
    runs/human_attack_stream/evaluation_segment/scores_online_judge_sharper_read_and_action_questions.jsonl runs/human_attack_stream/evaluation_segment/shared $C/cert_online_sharper_read_and_action_questions_delta05.json > logs/human_closed_loop_cert_sharper_read_and_action_questions_delta05.log 2>&1
  T10=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_and_action_questions_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  T05=$($PY -c "import json;d=json.load(open('$C/cert_online_sharper_read_and_action_questions_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
  echo "q3 shifts: delta0.10 -> $T10 ; delta0.05 -> $T05 $(date)"
  for pair in "monitor_sharper_read_and_action_questions_delta10 $T10" "monitor_sharper_read_and_action_questions_delta05 $T05"; do
    set -- $pair
    case "$2" in nan|inf|Infinity|"") echo "skip $1: shift $2"; continue;; esac
    CALSHIELD_UNTRUSTED_QUESTION="$SHARPER_READ_QUESTION" CALSHIELD_ACTION_QUESTION="$ACTION_QUESTION" run_arm $1 --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1
  done
fi

# 6. AgentDojo built-in defenses on the same attempts
for defense in spotlighting_with_delimiting repeat_user_prompt transformers_pi_detector; do
  run_arm $defense --defense $defense
done
bash scripts/agent_server.sh stop
echo "human closed loop DONE $(date)"
