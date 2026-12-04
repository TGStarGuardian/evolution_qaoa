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
    k = layer["index"]
    w = edge["w"]
    t = 1.0 if edge["triangles"] > 0 else 0.0
    if k == 0:
        d = theta[4] + t * theta[9]
        return [("rzz", 0, 1, (theta[3] + t * theta[8]) * w), ("rx", 0, d), ("rx", 1, d)]
    if k == 1:
        # Cartan-packed ZZ + YY: the pair-flip (YY) angle depends on local frustration (triangles).
        yy = theta[6] + (t * theta[15] if len(theta) > 15 else 0.0)
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, yy),
                ("rz", 1, (theta[5] + t * theta[10]) * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    d = theta[7] + t * theta[11]
    ph = "sdg" if w >= 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    t = 1.0 if node["triangles"] > 0 else 0.0
    return [("rx", 0, theta[layer["index"]] + t * theta[12 + layer["index"]])]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}


# Cartan-packed p=3 schedule; theta[15] = frustration offset of the layer-2 YY pair-flip angle
# (triangle edges: ZZ switched off in layer 2, cx pair used as a pure stronger YY mixer).
M = [1.07486, -1.95548, 0.26235]
ZZ1, D1 = 0.5025, -0.26304
ZZ2, A2 = -0.25382, math.pi / 4
D3 = 0.0895
TRI_E = [-0.1179, 0.0, 0.25382, 0.0]
TRI_N = [-0.11772, 0.0, 0.15055]
TRI_YY = [0.2]


def schedule(info, oracle):
    return list(M) + [ZZ1, D1, ZZ2, A2, D3] + TRI_E + TRI_N + TRI_YY
# EVOLVE-BLOCK-END
