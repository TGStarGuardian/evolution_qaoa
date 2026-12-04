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
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)
# (kick1, post1, pre1, kick2, post2, pre2, closure kick). The closure kick is enlarged to the
# 22-T island 0.295 and partly pulled back by a terminal counter-rotation (see mixer_node).
ANG = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 0.9230, 0.2950)
# Terminal counter-rotation after the colour-interleaved Clifford closure: merges with each
# qubit's last kick into rx(0.295 - 0.098) = rx(0.197), also a 22-T island -> zero extra T, cx.
TRIMS = (0.0, 0.0, -0.098)


def cost_edge(layer, theta, edge):
    theta = ANG
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        a = theta[6] if k == 2 else theta[3 * k]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        a, b = WORDS[k]
        s = 1.0 if w > 0 else -1.0
        t, c = (1, 0)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    kick = theta[6]
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, kick), ("rx", 1, kick)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    if layer["index"] != layer["p"] - 1:
        return []
    trim = TRIMS[min(layer["index"], 2)]
    if trim == 0.0:
        return []
    return [("rx", 0, trim)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}

# p = 3 with a YY pair-flip term in the middle layer (kappa_2), whose extra T cost is paid by
# snapping gamma_2 = pi/4 and beta_2 = pi/8 onto the Clifford+T grid (1 T per rotation).
# Free angles re-optimised by exact simulation on random n = 12 cubic graphs.
YY3 = ([0.4566, math.pi / 4, 1.0686],
       [1.0858 / 2.0, math.pi / 8, 0.4062 / 2.0],
       [0.0, 0.1773, 0.0792])


def schedule(info, oracle):
    # Angles are fixed inside the ansatz block (ANG, TRIMS); no oracle calls.
    return list(YY3[0]) + list(YY3[1]) + list(YY3[2])
# EVOLVE-BLOCK-END
