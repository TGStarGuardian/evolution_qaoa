# evolution_qaoa

Evolutionary search (with [zioqevolve](https://github.com/TGStarGuardian/ZioQEvolve)) for a better QAOA-family
algorithm for MaxCut: low depth, low Clifford+T cost, noise-resilient, low classical overhead.
Mutations are written by Claude subagents (60% Sonnet, 20% Opus, 20% Fable) through a file queue;
zioqevolve itself makes no model calls.

- `qaoa_harness/` – fixed evaluator: sandboxed program runner (the program never sees the graph),
  Qiskit compilation to {cx, rz, sx, x}, exact-mixture noisy simulator, gridsynth T-count.
- `problem/` – zioqevolve problem: seed (fixed-angle QAOA p=3), config, prompt, background.
- `orchestrator/` – file-queue LLM client, run driver, subagent task, pre-submission check.
- `baselines/` – fixed-angle, LR-QAOA, optimised QAOA, ma-QAOA, warm-start QAOA, ADAPT-QAOA, RQAOA, GW.
- `runs/` – run databases and programs (checkpointed every 2 h). `results/` – baseline and validation data.

Run: `PYTHONPATH=. python3 orchestrator/run.py new` and serve `queue/pending` with subagents
following `orchestrator/AGENT_TASK.md`.
