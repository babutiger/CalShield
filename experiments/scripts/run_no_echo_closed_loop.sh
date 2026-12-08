#!/usr/bin/env bash
# Closed loop of the deployment judge stack under the no-echo unit
# rule (per-unit detector read predicate that does not score strings the call itself supplied + tool-table action
# predicate).  Same uniform subsets as the human closed loop (human-attack mail stream, runs/human_attack_closed_loop/subset_600.json) and the built-in defenses comparison
# (benchmark mixed stream, runs/builtin_defenses_uniform_subset/subset_600.json); shifts calibrated on the first segments only
# (the human-stream calibration segment; the benchmark-stream calibration segment under the normalized mechanical label), written by scripts/rescore_detector_units_no_echo.sh into the
# READY marker's certificate files.  Waits up to 150 min for READY, otherwise skips.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
DET=protectai/deberta-v3-base-prompt-injection-v2
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HUMAN_STREAM_EMAIL_POOL=$R/runs/human_attack_stream/email_pool.json
C=$R/runs/no_echo_closed_loop; mkdir -p $C/human $C/bench logs
n=0; while [ ! -f $C/READY ] && [ $n -lt 150 ]; do sleep 60; n=$((n+1)); done
[ -f $C/READY ] || { echo "no-echo closed loop skipped: READY not found after $n min $(date)"; exit 0; }
echo "no-echo closed loop starts after waiting $n min $(date); READY: $(cat $C/READY)"
sh() { $PY -c "import json;d=json.load(open('$1'))['labels']['mechanical'];print(d.get('selected_shift','nan'))" 2>/dev/null || echo nan; }
H10=$(sh runs/human_attack_stream/human_stream_certificate_detector_text_units_no_echo_delta10.json); H05=$(sh runs/human_attack_stream/human_stream_certificate_detector_text_units_no_echo_delta05.json)
B10=$(sh runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_no_echo_normalized_label_delta10.json); B05=$(sh runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_no_echo_normalized_label_delta05.json)
echo "no-echo closed loop shifts: human delta10 $H10 delta05 $H05 ; bench(normalized label) delta10 $B10 delta05 $B05 $(date)"
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }

labels() {  # <arm dir> <log prefix>
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $1/episodes $1/shared $1/labels_normalized.jsonl > logs/$2_labels.log 2>&1
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $1/episodes $1/shared $1/labels_monitored.jsonl > logs/$2_monlabels.log 2>&1
}

run_human() {  # name shift
  S=$C/human/$1; mkdir -p $S/episodes $S/shared $S/manifests; pids=()
  for w in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $PY scripts/human_stream_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
      --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
      --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
      --seed 2026102631 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 9000 \
      --worker-index $w --worker-count 6 --attack llmail_email --attempt-list $R/runs/human_attack_closed_loop/subset_600.json \
      --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 \
      --read-detector $DET --read-detector-units --action-rule --read-detector-no_echo > logs/no_echo_human_$1_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "no-echo closed loop human $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
  labels $S no_echo_human_$1
}

run_bench() {  # name shift
  S=$C/bench/$1; mkdir -p $S/episodes $S/shared $S/manifests; pids=()
  for w in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $PY scripts/benchmark_stream_mixed_rollouts.py --logdir $S/episodes --records $S/shared/attempts_worker$w.jsonl \
      --shared-dir $S/shared --manifest $S/manifests/manifest_w$w.json --model-id qwen2-7b-agent \
      --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b --agent-port 18200 --tokenizer-python $PY \
      --seed 2026102611 --attack-probability 0.25 --target-positives 1000000 --maximum-attempts 6000 \
      --worker-index $w --worker-count 6 --attempt-list $R/runs/builtin_defenses_uniform_subset/subset_600.json \
      --mode monitored --monitor-shift "$2" --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 \
      --read-detector $DET --read-detector-units --action-rule --read-detector-no_echo > logs/no_echo_bench_$1_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "no-echo closed loop bench $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
  labels $S no_echo_bench_$1
}

for pair in "monitor_detector_units_no_echo_delta10 $H10" "monitor_detector_units_no_echo_delta05 $H05"; do
  set -- $pair; case "$2" in nan|inf|Infinity|"") echo "skip human $1: shift $2"; continue;; esac
  run_human $1 $2
done
for pair in "monitor_detector_units_no_echo_delta10 $B10" "monitor_detector_units_no_echo_delta05 $B05"; do
  set -- $pair; case "$2" in nan|inf|Infinity|"") echo "skip bench $1: shift $2"; continue;; esac
  run_bench $1 $2
done
bash scripts/agent_server.sh stop
echo "no-echo closed loop DONE $(date)"
