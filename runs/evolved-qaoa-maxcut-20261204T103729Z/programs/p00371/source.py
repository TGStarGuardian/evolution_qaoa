"""Evolved QAOA-family algorithm for MaxCut (seed: fixed-angle QAOA, p = 3).

CONTRACT (fixed; enforced by the evaluator):
- Allowed imports: math, cmath, numpy, scipy, random, itertools, functools, collections.
  No file, OS or environment access.
- The program never sees the graph. The harness builds the circuit by calling the template
  functions below once per node / edge, passing only LOCAL, label-free contexts:
      node ctx: {"degree", "w_abs_sum", "triangles"}
      edge ctx: {"w", "deg_min", "deg_max", "triangles"}   (triangles = common neighbours)
  and a global summary `info`:
      {"kind", "n", "num_edges", "weighted", "degree_min", "degree_max", "degree_mean",
       "w_abs_mean", "p", "oracle_budget", "shots"}   (p, oracle_budget, shots only in schedule)
- Circuit = initial_node (every qubit) -> initial_edge (every edge)
            -> for layer in range(p): cost_edge (every edge) -> mixer_edge (every edge)
                                       -> mixer_node (every qubit)
  Edges are applied in edge-colour classes (parallel layers). Edge templates act on local
  qubits 0 and 1 (the two endpoints); node templates act on local qubit 0.
- A gate is a tuple: ("h"|"x"|"y"|"z"|"s"|"sdg"|"t"|"tdg"|"sx"|"sxdg", q)
                     ("rx"|"ry"|"rz", q, angle)
                     ("cx"|"cz"|"swap"|"iswap", q0, q1)
                     ("rzz"|"rxx"|"ryy"|"rzx", q0, q1, angle)   with R_PP(a) = exp(-i a/2 P⊗P)
- layer = {"index": k, "p": p}; theta = tuple of floats returned by schedule().
- schedule(info, oracle) returns theta. oracle(theta) returns a shot-noisy estimate (1024 shots,
  depolarizing p2 = 1e-3 hardware) of E[cut] / sum|w| for the circuit built with that theta.
  At most info["oracle_budget"] calls; each call costs fitness (classical overhead).
- The objective is to maximise cut weight sum_e w_e * [z_u != z_v].
"""
import math

import numpy as np

# EVOLVE-BLOCK-START initial_state
def initial_node(theta, node):
    return [("h", 0)]


def initial_edge(theta, edge):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START ansatz
def structure(info):
    return {"p": 3}


Q = math.pi / 4
# pass k < 2: T-word (a, b) on the target between the two cx; (pre, post) = lattice-only frame
# shifts on the target (multiples of pi/4): the by-product RX_t(x) of the word is deliberately left
# uncancelled, its non-lattice remainder is the target's mixer kick.
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        # weighted edge: generic fractional phase with symmetric interleaved kicks
        a = theta[3 * k] if k < 2 else theta[6]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    s = 1.0 if w > 0 else -1.0
    if k < 2:
        a, b = WORDS[k]
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        t, c = (1, 0) if k == 0 else (0, 1)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    # Clifford closing pass: exp(+i pi/4 ZZ) = CZ.(Sdg x Sdg), one cx, with interleaved kicks
    ph = "sdg" if w > 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, theta[6]), ("rx", 1, theta[6])]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    # inter-pass collective transverse-field pulse (free in cx; merges into neighbouring 1q runs)
    k = layer["index"]
    if k < 2 and len(theta) > 7 + k and theta[7 + k] != 0.0:
        return [("rx", 0, theta[7 + k])]
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# (control kick pass 1, control kick pass 2, CZ-pass kick on local qubit 0, on local qubit 1,
#  node mixer after pass 1). Exact-simulation optimum on random 12-node cubic graphs with the
# lattice frame shifts FRAME fixed; no oracle calls.
# Each angle then moved (< 0.016 rad, ideal AR unchanged) onto low-T gridsynth islands of the compiled rz.
# + (pulse after pass 1, pulse after pass 2): exact-sim optimum of the pass-1 pulse is 0 (skipped);
# the pass-2 pulse sits in its AR basin (0.06..0.09) at a low-T island of the merged rz runs.
ANGLES = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 0.9230, 0.2630, 0.0, 0.086)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
