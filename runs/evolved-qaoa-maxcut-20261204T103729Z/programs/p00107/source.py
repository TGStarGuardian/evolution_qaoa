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
# Colour-interleaved mixing ("edge-Trotterised" QAOA): every edge gate is followed by a small
# rx(eps_k) on both endpoints, so each qubit is mixed between its 3 successive cost gates instead
# of only once per layer. The last layer's phase is exactly gamma = pi/2, i.e. a Clifford CZ
# (1 cx per edge instead of 2): cx depth 8 + 8 + 4 = 20, cx count 90.
# Frustration-aware phases: an edge inside a triangle (local ctx "triangles" > 0) can never be
# cut together with both triangle partners, so its ZZ phase is damped to TRI_GAMMA[k] in the
# non-Clifford layers (fitted on random n = 12 cubic graphs with triangles, then snapped to
# angles with low gridsynth T cost: 22 T each). Same gates, same cx: cost-neutral.
TRI_GAMMA = (0.385, 0.9425)


def structure(info):
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    p = layer["p"]
    w = edge["w"]
    eps = theta[p + k]
    if k == p - 1 and w == 1.0:
        # exp(+i (pi/4) ZZ) = CZ (Sdg x Sdg) up to global phase: 1 cx, Clifford
        gates = [("cz", 0, 1), ("sdg", 0), ("sdg", 1)]
    else:
        gamma = theta[k] if k < p - 1 else math.pi / 2
        if k < p - 1 and edge.get("triangles", 0) > 0 and k < len(TRI_GAMMA):
            gamma = TRI_GAMMA[k]
        gates = [("rzz", 0, 1, -gamma * w)]
    return gates + [("rx", 0, eps), ("rx", 1, eps)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    # end-of-layer rotation; merges with the last interleaved rx(eps) into rx(a_k)
    k = layer["index"]
    p = layer["p"]
    return [("rx", 0, theta[2 * p + k] - theta[p + k])]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# theta = [gamma_1, gamma_2, (unused), eps_1, eps_2, eps_3, a_1, a_2, a_3]
# a_1 = pi/4 (1 T), a_3 = 0 (Clifford); the rest optimised on random n = 12 cubic graphs.
CI3 = ([0.4559, 0.995, 0.0], [0.3517, 0.385, 0.3279], [math.pi / 4, 0.6283, 0.0])


def schedule(info, oracle):
    g, e, a = CI3
    return list(g) + list(e) + list(a)
# EVOLVE-BLOCK-END
