#!/usr/bin/env bash
# The benchmark-stream evaluation segment unit-level detector + tool-table action file (GPU beside the server), after the offline detector_units job.
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; PY=${PYTHON:-python3}; cd $R
export PYTHONPATH=$R/artifact/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DETECTOR_UNITS DONE" logs/detector_units_offline.log 2>/dev/null; do sleep 30; done
$PY scripts/detector_unit_scores.py protectai/deberta-v3-base-prompt-injection-v2 --rule-action runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units.jsonl.tmp && mv runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units.jsonl.tmp runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units.jsonl
echo "benchmark-stream evaluation segment detector_units exit=$? $(date)"
