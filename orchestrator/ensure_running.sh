#!/bin/bash
# Make sure the main evolver run is alive; resume it from its database if not.
cd /home/claude/evolution_qaoa
RUN=$(cat work/main_run_dir 2>/dev/null)
if [ -z "$RUN" ]; then echo "no main run recorded"; exit 1; fi
if pgrep -f "orchestrator/run.py" | xargs -r ps -o args= -p | grep -q "$RUN\|new"; then
  echo "running: $RUN"
else
  nohup python3 orchestrator/run.py resume "$RUN" >> work/main.log 2>&1 &
  echo "resumed: $RUN"
fi
