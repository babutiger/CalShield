#!/usr/bin/env bash
# Detector-gate arms under the normalized label: the deployment judge stack (per-unit detector read predicate + tool-table action
# predicate) on the uniform 600-attempt subset, closed loop, with the uniform-path shift calibrated on the benchmark-stream calibration segment under the
# normalized mechanical label (labels_normalized.jsonl: mech_normalized; 275 positives) instead of the artifact
# scorer exact-match label (121 positives) that run_detector_gate_arms.sh used.  Certificates: runs/benchmark_mixed_stream/normalized_label/.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
DET=protectai/deberta-v3-base-prompt-injection-v2
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
C=$R/runs/detector_gate_arms_normalized_label; mkdir -p $C logs
[ -s runs/builtin_defenses_uniform_subset/subset_600.json ] || { echo "detector-gate details skipped: no uniform subset"; exit 0; }
for d in 05 10; do
  [ -s runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_normalized_label_d$d.json ] || { echo "detector-gate details skipped: missing normalized_label certificate d$d"; exit 0; }
done
bash scripts/agent_server.sh start-agent || { echo "agent server failed"; exit 1; }
U10=$($PY -c "import json;d=json.load(open('runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_normalized_label_delta10.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
U05=$($PY -c "import json;d=json.load(open('runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_normalized_label_delta05.json'))['labels']['mechanical'];print(d.get('selected_shift','nan'))")
echo "detector-gate details detector_units normalized-label shifts: delta0.10 -> $U10 ; delta0.05 -> $U05 $(date)"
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
      > logs/e12d2_$1_w$w.log 2>&1 &
    pids+=($!)
  done
  fail=0; for pid in "${pids[@]}"; do wait $pid || fail=1; done
  echo "detector-gate details $1 finished fail=$fail attempts=$(cat $S/shared/attempts_worker*.jsonl 2>/dev/null | wc -l) $(date)"
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/benchmark_stream_normalized_labels.py $S/episodes $S/shared $S/labels_normalized.jsonl > logs/e12d2_$1_labels.log 2>&1
  PYTHONPATH=artifact/scripts:artifact/src:scripts $PY scripts/closed_loop_monitored_labels.py $S/episodes $S/shared $S/labels_monitored.jsonl > logs/e12d2_$1_monlabels.log 2>&1
done
bash scripts/agent_server.sh stop
echo "detector-gate details DONE $(date)"
