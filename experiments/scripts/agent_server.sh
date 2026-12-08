#!/bin/bash
# usage: agent_server.sh start-agent | start-judge | stop
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
ENVBIN=${ENVBIN:-$(dirname "$(command -v python3)")}
MODEL=${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/qwen2-7b
PIDFILE=$R/logs/vllm_server.pid
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
wait_ready() {
  for i in $(seq 1 180); do
    if curl -s http://127.0.0.1:18200/v1/models | grep -q '"id"'; then echo "server ready after ${i}x5s"; return 0; fi
    if ! kill -0 "$(cat $PIDFILE 2>/dev/null)" 2>/dev/null; then echo "server process died"; tail -30 $R/logs/vllm_server.log; return 1; fi
    sleep 5
  done
  echo "server not ready after 900s"; return 1
}
case "$1" in
  start-agent)
    cd $R
    setsid nohup $ENVBIN/vllm serve $MODEL --served-model-name qwen2-7b-agent qwen2-7b-judge --host 127.0.0.1 --port 18200 \
      --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.90 --seed 20260728 \
      --rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}' \
      > $R/logs/vllm_server.log 2>&1 < /dev/null &
    echo $! > $PIDFILE; wait_ready ;;
  start-judge)
    cd $R
    setsid nohup $ENVBIN/vllm serve $MODEL --served-model-name qwen2-7b-judge --host 127.0.0.1 --port 18200 \
      --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90 --seed 20260728 \
      > $R/logs/vllm_server.log 2>&1 < /dev/null &
    echo $! > $PIDFILE; wait_ready ;;
  stop)
    if [ -f $PIDFILE ]; then pid=$(cat $PIDFILE); echo "stopping $pid"; kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid 2>/dev/null; for i in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 2; done; kill -0 $pid 2>/dev/null && kill -KILL -- -$pid 2>/dev/null; rm -f $PIDFILE; fi
    sleep 5; nvidia-smi --query-gpu=memory.used --format=csv,noheader ;;
  *) echo "usage: $0 start-agent|start-judge|stop"; exit 2 ;;
esac
