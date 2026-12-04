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
# T-word phase separators in passes 0,1 (2 cx, all gates on the pi/4 lattice) and a Clifford CZ pass 2,
# plus a Clifford "echo" CZ pass appended to the last layer through mixer_edge (1 cx per edge): the
# 1-cx CZ.(Sdg x Sdg) entangler re-used as a second Trotter sweep of the kicks. 2+2+1+1 = 6 cx/edge
# (24 cx layers = limit) instead of 4 YY/CZ passes from the parent.
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2, math.pi / 2)


def _cz_pass(w, ka, kb):
    ph = "sdg" if w > 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, ka), ("rx", 1, kb)]


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        a = theta[3 * k] if k < 2 else theta[6]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        a, b = WORDS[k]
        s = 1.0 if w > 0 else -1.0
        t, c = (1, 0) if k == 0 else (0, 1)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    return _cz_pass(w, theta[6], theta[6])


def mixer_edge(layer, theta, edge):
    if layer["index"] == layer["p"] - 1 and abs(abs(edge["w"]) - 1.0) <= 1e-9:
        return _cz_pass(edge["w"], theta[7], theta[7])
    return []


def mixer_node(layer, theta, node):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# (kick1, post1, pre1, kick2, post2, pre2, kick3, kick4): exact-simulation optimum of the double
# Clifford closure; pass-1/2 angles moved onto low-T gridsynth islands (T budget), echo kick 0 (free).
ANGLES = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 0.9230, 0.2630, 0.0)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
