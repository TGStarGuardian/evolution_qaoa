#!/bin/bash
# Make sure the main evolver run is alive; resume it from its database if not.
cd /home/claude/evolution_qaoa
RUN=$(cat work/main_run_dir)
PID=$(cat work/main.pid 2>/dev/null)
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  echo "running: pid $PID"
else
  for f in queue/pending/*.json; do [ -e "$f" ] && mv "$f" queue/archive/; done
  nohup python3 orchestrator/run.py resume "$RUN" --force >> work/main.log 2>&1 &
  echo $! > work/main.pid
  echo "resumed: $RUN (pid $!)"
fi
