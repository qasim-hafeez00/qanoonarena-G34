#!/usr/bin/env bash
# Live progress of the detached run queue (scripts/colab_queue.py); prints every 5 minutes.
# Running it as a notebook cell also keeps the Colab runtime marked as active.
cd "$(dirname "$0")/.." || exit 1
while true; do
  date
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  pgrep -f 'python scripts/[c]olab_queue.py' >/dev/null && echo "queue: running" || echo "queue: NOT running"
  for f in $(ls -t outputs/logs/q_*_run.txt 2>/dev/null | head -3); do
    echo "$(basename "$f"): $(tail -c 2000 "$f" | tr '\r' '\n' | grep -a session | tail -1)"
  done
  echo "results: $(ls results 2>/dev/null | grep -c pred.jsonl) pred files"
  echo
  sleep "${1:-300}"
done
