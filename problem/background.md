# Goal
Find a QAOA-family algorithm for MaxCut that beats the state of the art at matched or lower
quantum cost. A good program has: low two-qubit depth, low Clifford+T cost (T-count), high
approximation ratio (AR) under hardware noise, little classical work (few oracle calls), and an
idea that is genuinely new (publishable), not a re-implementation of a known method.

# How you are scored (the evaluator is fixed; you cannot change it)
- 6 fresh random 3-regular graphs, n = 12 qubits, each time. You never see the graph: the harness
  calls your template functions with local, label-free contexts (see the program's docstring), so
  instance-specific classical solving is impossible by construction. The only window on the
  instance is the oracle (noisy, 1024 shots, at most 32 calls; each call costs 0.01/32 fitness).
- Your circuit is compiled to {cx, rz, sx, x} with all-to-all connectivity (Qiskit, opt. level 1),
  then simulated exactly under depolarizing noise p2 in {1e-4, 1e-3, 3e-3, 1e-2} (cx error p2,
  sx/x error p2/10, rz error-free/virtual, readout error p2).
- AR = (E[cut] - Cmin)/(Cmax - Cmin). score = mean over the 6 graphs of
  [your AR averaged over the 4 noise levels  -  the same for fixed-angle p=3 QAOA on the same graph]
  minus 0.01 * oracle_calls / 32. So score 0 = the seed; +0.01 = one AR point better than the seed.
- HARD LIMITS (program rejected otherwise): cx depth and T-count must not exceed those of
  standard p=3 QAOA on the same graph (about 24 cx layers and ~2900 T for n = 12).
- T-count: every compiled rz angle that is a multiple of pi/2 is free (Clifford), an odd
  multiple of pi/4 costs 1 T, any other angle costs ~30-35 T (gridsynth, eps = 1e-3).
  Rotation angles that land on multiples of pi/4 are therefore almost free in T-count.
  Note that the transpiler merges adjacent single-qubit gates, so what counts is the final rz angles.
- cx cost of templates: rzz/rxx/ryy/rzx = 2 cx each; cx/cz = 1; swap = 3.
- MAP-Elites keeps diversity along T-count and cx depth, so a cheaper program with slightly lower
  AR can still survive in its own niche.

# Seed / baselines (n = 12, 3-regular, this evaluator)
- Seed = fixed-angle QAOA p = 3 (Wurtz-Lykov angles, no oracle): ideal AR ~0.896,
  noisy AR ~0.895 / 0.885 / 0.865 / 0.803 at p2 = 1e-4 / 1e-3 / 3e-3 / 1e-2; cx depth 24; T ~2930.
- Known methods you should beat rather than copy: standard/optimised QAOA, fixed-angle and
  parameter-transfer QAOA, linear-ramp QAOA (LR-QAOA, gamma and beta ramps), warm-start QAOA
  (Egger et al.; needs a classical solution, unavailable here), ADAPT-QAOA (operator pools incl.
  Y-type mixers), multi-angle QAOA (ma-QAOA), recursive QAOA, XY/Grover mixers, counterdiabatic
  (CD-QAOA) terms, QAOA+ with extra entangling mixers. Re-using one of these unchanged is not
  novel; combining ideas in a new, well-motivated way, or a new structure, is.

# Useful facts
- RZZ(-gamma*w) on an edge implements exp(+i gamma w ZZ/2), i.e. the MaxCut phase separator.
- For depth: edge templates run in ~4 parallel colour classes; each 2-qubit rotation is 2 cx,
  so one standard QAOA layer costs ~8 cx layers and 3 layers hit the depth limit (24).
  Anything that gets more AR per cx layer wins on both depth and noise.
- Under noise, AR decays roughly like (1 - p2)^(cx count); fewer cx gates trades against
  expressivity. Single-qubit gates (except sx/x) are nearly free in noise.

# Already in the population (copying these produces a DUPLICATE and is wasted)
- Snapping the middle gamma of p=3 QAOA to pi/4 (T-count x0.81) and re-tuning the three p=3 angles for
  n=12 (+0.001..0.002) are already done. Do NOT submit them again, in any form.
- Gains now have to come from STRUCTURE: what gates the templates emit (e.g. extra single-qubit or
  two-qubit terms that fit inside existing cx pairs), how layers are arranged (fewer, richer layers;
  different first/last layers), mixers, initial states, Clifford+T-aware parametrisations of many
  angles at once, local-context rules, or a cheap principled use of the oracle.
- ma-QAOA p=1 optimised per instance converges to Clifford angles (AR ~0.82, T ~200): Clifford-only
  circuits are cheap but classically simulable and weak; a good algorithm should beat that point.
- Triangle-aware damping/rescaling of gamma or beta (by triangle count, many variants) has been tried
  >20 times with gains <= 0.001: it is exhausted. Also exhausted: snapping beta2 to pi/8, dropping or
  re-adding small YY terms one layer at a time, and copying an inspiration program unchanged.
- Current best family (fitness ~+0.02): colour-interleaved rx kicks between edge-colour passes, a
  1-cx Clifford CZ (gamma = pi/2) closing layer, ZZ+YY sharing one cx pair, angles on low-T islands.
  Improvements should be NEW mechanisms on top of it, or a different family that beats it.
