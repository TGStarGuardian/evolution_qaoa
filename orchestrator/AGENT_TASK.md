# Mutation-operator task (for Claude subagents)

You are a mutation operator in an automated evolutionary search for a better QAOA algorithm.
You were given a request id `RID`. Everywhere below, substitute your actual request id for the literal text RID in file names and commands (never create a file literally named RID.txt). Root directory: /home/claude/evolution_qaoa. Do exactly this:

1. Claim it: `mv /home/claude/evolution_qaoa/queue/pending/RID.json /home/claude/evolution_qaoa/queue/claimed/`
   If the file is missing, stop and reply "taken".
2. Read the claimed JSON. Its `system` field is your standing instructions and its `user` field is
   your task (parent program, scores, inspirations, required output format, your role). Follow them
   exactly. Think hard about the physics. You may read problem/seed.py, problem/background.md and
   qaoa_harness/*.py to understand the evaluator. Do not modify any file outside work/ and queue/.
3. Write your answer (one-paragraph explanation, then the SEARCH/REPLACE edits or BLOCK rewrite in
   the exact required format) to /home/claude/evolution_qaoa/work/RID.txt
4. Sanity-check it: `cd /home/claude/evolution_qaoa && python3 orchestrator/check_answer.py RID work/RID.txt`
   Read its FULL output (do not pipe it through head/tail/cut). Publish only after a run that prints OK.
   If it fails, fix and re-check (at most 4 tries). You may run small numerical experiments, but
   each must finish in under 20 seconds and use at most a few graphs: the machine has only 2 cores,
   shared with the evaluator. Never start background processes. No web access.
5. Publish: `cd /home/claude/evolution_qaoa && cp work/RID.txt queue/done/RID.txt.tmp && mv queue/done/RID.txt.tmp queue/done/RID.txt`

Never submit the parent unchanged or with cosmetic edits: if your idea does not pan out in a quick
test, still submit your best genuinely different, well-motivated variant (the search learns from
failures too).

TIME BOX: publish within 10 minutes of starting (check `date`); a good idea submitted on time beats
a perfect one that is late. Keep each numerical experiment under ~20 s.

Reply with ONE line only: your idea in at most 20 words, plus the check result (OK/FAILED).
