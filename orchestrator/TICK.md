# Orchestrator tick (for the main session, every wake-up)

Run start (evolution clock): 2026-12-04T10:37Z. Evolution ends 2026-12-06T02:37Z (40 h);
then Vast validation, novelty check, write-up, PR; everything done by 2026-12-06T10:37Z (48 h).

1. `bash orchestrator/ensure_running.sh` (resumes the evolver if it died; fix and resume on error).
2. `python3 orchestrator/salvage.py; python3 orchestrator/next.py 5` and start one background
   subagent per printed line (model from the line; prompt: "Read .../orchestrator/AGENT_TASK.md and
   carry it out for request id RID = <RID>."). Keep about 5 mutation subagents in flight.
3. Every ~2 h: checkpoint — `git add -A && git commit` (attribution lines) and push to run/2026-12-04.
4. Every ~6 h: status message to the user (best score vs baselines, proposals by model, Vast spend,
   problems). Log the time in work/last_status.
5. Before the turn ends: schedule the next wake-up (send_later, ~30 min).
