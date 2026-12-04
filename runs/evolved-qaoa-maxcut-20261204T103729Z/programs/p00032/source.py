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


def cost_edge(layer, theta, edge):
    # KAK-fused phase separator: one 2-cx slot carries exp(+i gamma w ZZ/2) exp(-i alpha w YY/2).
    # ZZ and YY commute, and CX (RX(a) x RZ(-g)) CX = exp(-i a XX/2) exp(+i g ZZ/2); conjugating
    # by S x S turns XX into YY. Same cx count/depth as RZZ, i.e. as standard QAOA.
    p = layer["p"]
    k = layer["index"]
    w = edge["w"]
    gamma = theta[k]
    alpha = theta[2 * p + k]
    if abs(alpha) < 1e-12:
        return [("rzz", 0, 1, -gamma * w)]
    return [("sdg", 0), ("sdg", 1),
            ("cx", 0, 1), ("rx", 0, alpha * w), ("rz", 1, -gamma * w), ("cx", 0, 1),
            ("s", 0), ("s", 1)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Instance-independent angles, fitted offline (exact state vectors, ensemble of random n = 12
# 3-regular graphs) and then made Clifford+T-aware: gamma_2 = pi/4 and beta_2 = pi/8 sit on the
# T-grid (1 T per rotation), the remaining free angles are nudged (< 0.02 rad) to values whose
# eps = 1e-3 gridsynth circuits are short.  Layout: [gamma_1..3, beta_1..3, alpha_1..3].
ANGLES = [0.455614, math.pi / 4, 1.04804, 0.556799, math.pi / 8, 0.192225, 0.0, 0.196787, 0.090669]


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
