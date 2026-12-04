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


TRI_EDGE_SLOPE = (-0.17, 0.0, -0.10)
TRI_NODE_SLOPE = (-0.09, 0.0, 0.12)


def _slope(table, layer):
    k, p = layer["index"], layer["p"]
    if p == len(table):
        return table[k]
    s = (k + 0.5) / p * len(table) - 0.5
    i = min(max(int(math.floor(s)), 0), len(table) - 2)
    f = min(max(s - i, 0.0), 1.0)
    return (1.0 - f) * table[i] + f * table[i + 1]


def cost_edge(layer, theta, edge):
    k, p = layer["index"], layer["p"]
    gamma = theta[k]
    t = edge.get("triangles", 0) or 0
    gamma = gamma * max(0.0, 1.0 + _slope(TRI_EDGE_SLOPE, layer) * t)
    # optional in-pair counterdiabatic angle (theta[2p + k]); 0 -> plain RZZ
    c = theta[2 * p + k] if len(theta) >= 3 * p else 0.0
    if abs(c) < 1e-12:
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
        return [("rzz", 0, 1, -gamma * edge["w"])]
    # cx . [rz(-gamma w) ; ry(c)] on target . cx
    #   = exp(+i gamma w ZZ/2) followed by exp(-i c/2 Z0 Y1): ZZ phase + first-order CD (ZY) term,
    #   both inside the same two cx gates (no extra two-qubit cost).
    return [("cx", 0, 1), ("rz", 1, -gamma * edge["w"]), ("ry", 1, c), ("cx", 0, 1)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    t = node.get("triangles", 0) or 0
    beta = beta * max(0.0, 1.0 + _slope(TRI_NODE_SLOPE, layer) * t)
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, math.pi / 4, 0.937], [0.609, 0.459, 0.235]),
}


# p = 3 with in-pair CD term in layer 0 only; gamma2 = pi/4 and beta2 = pi/8 are Clifford+T
# (repaying the T-count of the extra first-layer rotation).
CD3 = ([0.4153, math.pi / 4, 0.933], [0.563, math.pi / 8, 0.211], [-0.0513, 0.0, 0.0])


def schedule(info, oracle):
    p = info["p"]
    if p == 3 and not info.get("weighted"):
        g, b, c = CD3
        return list(g) + list(b) + list(c)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas)
# EVOLVE-BLOCK-END
