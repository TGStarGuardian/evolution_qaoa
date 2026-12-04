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
    p = layer["p"]
    w = edge["w"]
    gamma = theta[k]
    kappa = theta[2 * p + k] if len(theta) > 2 * p + k else 0.0
    # frustration-aware renormalisation: triangle edges get their own angles in layers 1 and 3
    if p == 3 and k != 1 and edge.get("triangles", 0) > 0 and len(theta) >= 14:
        if k == 0:
            gamma = theta[9]
        else:
            gamma = theta[10]
            kappa = theta[11]
    if kappa == 0.0:
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
        return [("rzz", 0, 1, -gamma * w)]
    # exp(+i gamma w ZZ/2) * exp(-i kappa w YY/2): same 2 cx as RZZ.
    # cx (rx_c(kappa) x rz_t(-gamma)) cx = exp(-i kappa XX/2) exp(+i gamma ZZ/2);
    # conjugating with S on both qubits maps XX -> YY and leaves ZZ unchanged.
    return [("sdg", 0), ("sdg", 1),
            ("cx", 0, 1),
            ("rx", 0, kappa * w), ("rz", 1, -gamma * w),
            ("cx", 0, 1),
            ("s", 0), ("s", 1)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    p = layer["p"]
    beta = theta[p + k]
    # vertices in a triangle get a slightly stronger mixer in layers 1 and 3
    if p == 3 and k != 1 and node.get("triangles", 0) > 0 and len(theta) >= 14:
        beta = theta[12] if k == 0 else theta[13]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}

# p = 3 with YY pair-flip terms in layers 2 and 3 (layer 1 stays plain RZZ: a third gadget busts the T budget, tested); free angles sit on low-T islands.
YY3 = ([0.4565, math.pi / 4, 1.0555],
       [(math.pi - 2.0272) / 2.0, math.pi / 8, (math.pi - 2.75695) / 2.0],
       [0.0, math.pi - 2.94465, math.pi - 3.0520])


# Triangle-local angles [gamma_1, gamma_3, kappa_3, beta_1, beta_3] for edges / vertices in a
# triangle: ~(x0.90, x1.01, x0.89, x1.04, x1.08) of the tree-like ones, snapped to low-T islands.
TRI3 = [0.41085, 1.06851, math.pi - 3.06216, (math.pi - 1.98172) / 2.0, (math.pi - 2.73038) / 2.0]


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        g, b, k = YY3
        return list(g) + list(b) + list(k) + list(TRI3)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
