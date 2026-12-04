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
# p00250 T-word passes 0,1 + 1-cx Clifford CZ closure pass 2 (angles hardcoded, theta unused).
# New: frustration-oriented words -- on triangle edges the word's target/control roles are swapped
# (zero cx/T cost; only which endpoint carries the pre/post rx vs the kick changes).
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)
ANG = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 0.9230, 0.2630)


def cost_edge(layer, theta, edge):
    th = ANG
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        a = th[6] if k == 2 else th[3 * k]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    s = 1.0 if w > 0 else -1.0
    if k < 2:
        kick, post, pre = th[3 * k], th[3 * k + 1], th[3 * k + 2]
        a, b = WORDS[k]
        t, c = (1, 0) if k == 0 else (0, 1)
        if (edge.get("triangles", 0) or 0) >= 1:
            t, c = c, t
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    kick = th[6]
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, kick), ("rx", 1, kick)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.435, math.pi / 4, 0.913], [0.554, math.pi / 8, 0.223]),
}


def schedule(info, oracle):
    gammas, betas = FIXED[info["p"]]
    return list(gammas) + list(betas)
# EVOLVE-BLOCK-END
