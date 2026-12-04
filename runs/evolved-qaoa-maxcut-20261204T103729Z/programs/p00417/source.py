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


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(w - 1.0) > 1e-9:
        a = theta[3 * k] if k < 2 else theta[6]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        a, b = WORDS[k]
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        t, c = (0, 1) if k == 0 else (1, 0)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, a * Q), ("rx", t, b * Q), ("rz", t, a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, theta[6]), ("rx", 1, theta[7])]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    if layer["index"] == 2:
        return [("rx", 0, theta[8])]
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
# Gridsynth-island angles: each angle is moved (by < 0.035 rad, inside the flat AR basin of the
# Wurtz-Lykov angles) to the centre of a nearby interval where the eps = 1e-3 Clifford+T
# synthesis of the compiled rz is short. Compiled rz angles: -gamma (rzz) and pi + 2*beta (rx).
# T per rotation: gammas 28, 28, 22 (was 30, 32, 34); betas 22, 22, 22 (was 34, 36, 30).
# p = 3: angles re-optimised jointly with the final-layer YY angle (last entry) on random
# n = 12 3-regular graphs (statevector, triangle damping included).
ANGLES = (0.5025, 3 * math.pi / 4, 1.8245, 0.3850, 1.3740, 0.9230, 0.2630, 0.2630, 0.10)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
