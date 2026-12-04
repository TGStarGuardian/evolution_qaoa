#!/bin/bash
# usage: tick.sh N  -> keep evolver alive, salvage orphans, print up to N requests to dispatch
cd /home/claude/evolution_qaoa
bash orchestrator/ensure_running.sh | grep -v '^running' 
P=$(cat work/main.pid); for f in queue/claimed/*.json; do [ -e "$f" ] && case "$f" in *-$P-*) ;; *) mv "$f" queue/archive/;; esac; done
python3 orchestrator/salvage.py
python3 orchestrator/next.py auto "${1:-6}"
