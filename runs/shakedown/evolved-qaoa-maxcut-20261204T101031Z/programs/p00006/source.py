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
    gamma = theta[k]
    kick = theta[2 * layer["p"] + k] if len(theta) > 2 * layer["p"] + k else 0.0
    # CX-sandwich sharing: cx . [rz on target, rx on control] . cx
    #   rz(target)  -> exp(+i gamma w ZZ/2)   (the MaxCut phase separator, as RZZ(-gamma w))
    #   rx(control) -> exp(-i kick XX/2)      (pair-flip co-mixer, commutes with this edge's ZZ)
    # Both come out of the same 2 cx, so the XX kick costs no two-qubit gate and no cx depth.
    gates = [("cx", 0, 1), ("rz", 1, -gamma * edge["w"])]
    if abs(kick) > 1e-12:
        gates.append(("rx", 0, kick))
    gates.append(("cx", 0, 1))
    return gates


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}


def schedule(info, oracle):
    p = info["p"]
    if p != 3:
        gammas, betas = FIXED[p]
        return list(gammas) + list(betas) + [0.0] * p
    # Clifford+T-aware kicked schedule (theta = gammas, betas, XX-kick angles):
    #   gamma_2 = pi/4          -> every layer-2 phase gate is a single T
    #   beta_1 = beta_2 = pi/8  -> rx(pi/4) mixers, a single T each
    #   kick_3 = 0              -> last layer is a plain QAOA layer
    # which pays (in T-count) for the two arbitrary XX-kick angles of layers 1 and 2.
    gammas = [0.414, math.pi / 4.0, 0.930]
    betas = [math.pi / 8.0, math.pi / 8.0, 0.240]
    kicks = [0.220, 0.100, 0.0]
    return gammas + betas + kicks
# EVOLVE-BLOCK-END
