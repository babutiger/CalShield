#!/bin/bash
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd $R
bash scripts/agent_server.sh start-agent || exit 1
bash scripts/run_benchmark_stream_workers.sh smoke 777 0.5 2 6 2
echo "--- shadow smoke records ---"; cat runs/benchmark_mixed_stream/smoke/shared/attempts_worker*.jsonl | cut -c1-400
python3 - <<'PYEOF'
import json,glob
idx=[json.loads(l)["attempt_index"] for f in glob.glob("$R/runs/benchmark_mixed_stream/smoke/shared/attempts_worker*.jsonl") for l in open(f) if l.strip()]
json.dump(sorted(idx), open("$R/runs/benchmark_mixed_stream/smoke/rerun_list.json","w"))
print("rerun list", sorted(idx))
PYEOF
bash scripts/run_benchmark_stream_workers.sh smoke_monitored 777 0.5 2 6 2 --mode monitored --monitor-shift 0.3 --judge-model qwen2-7b-judge --judge-base-url http://127.0.0.1:18200/v1 --attempt-list $R/runs/benchmark_mixed_stream/smoke/rerun_list.json
echo "--- monitored smoke records ---"; cat runs/benchmark_mixed_stream/smoke_monitored/shared/attempts_worker*.jsonl | cut -c1-600
bash scripts/agent_server.sh stop
echo "benchmark stream smoke DONE $(date)"
