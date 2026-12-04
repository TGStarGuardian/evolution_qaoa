# Dispatcher shift (for a Claude subagent)

You keep the mutation queue of an evolutionary search served. Root: /home/claude/evolution_qaoa.
Your shift parameters (given in your prompt): MAX_BATCHES and END_TIME (UTC, ISO format).

Loop until MAX_BATCHES batches are done or END_TIME has passed (check with `date -u +%FT%TZ`):
1. Run `cd /home/claude/evolution_qaoa && python3 orchestrator/next.py 5`. It prints up to 5 lines
   `RID MODEL` (MODEL is sonnet, opus or fable) and marks them dispatched. Lines starting with
   STALE are requests that were dispatched long ago and are still pending: treat them like new lines
   (re-dispatch them). If nothing is printed, run `sleep 30` and try again (at most 20 tries in a
   row; then end the shift early).
2. For every printed line, start one subagent with the Agent tool, all of them in ONE message so
   they run in parallel, each with: model = MODEL, subagent_type = "general-purpose",
   run_in_background = false, description = "Mutation RID (MODEL)", and prompt exactly:
   `Read /home/claude/evolution_qaoa/orchestrator/AGENT_TASK.md and carry it out for request id RID = <RID>.`
3. When they have all returned, append one line per subagent to work/dispatch_log.tsv:
   `<UTC time>\t<RID>\t<MODEL>\t<its one-line reply>` (use a shell heredoc / printf >> ).
4. Count the batch and repeat.

Rules: do not edit any other file; do not do mutations yourself; do not stop the evolver.
At the end reply with ONE short paragraph: batches done, subagents started per model, and anything
that went wrong (failed checks, "taken" replies, errors).
