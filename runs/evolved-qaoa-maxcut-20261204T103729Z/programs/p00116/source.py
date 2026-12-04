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
# Clifford tail with in-sweep mixing (T-budgeted):
#   layers 1,2: RZZ(gamma_k) per edge + rx mixer (layer-2 mixer = rx(pi/4), 1 T per qubit)
#   layer 3:    gamma = pi/2 == CZ.(Sdg x Sdg) (1 cx, Clifford), each CZ followed by rx(eps) on
#               both endpoints (mixing interleaved with the colour sweep); no separate mixer.
# cx depth 8 + 8 + 4 = 20, cx count 90; synthesised rotations 36 + 12 + 36 = 84 (< 90 of p = 3 QAOA).
# Constants are self-contained (theta from the schedule block is not used); optimised by exact
# simulation on random n = 12 cubic graphs.
_CT_G = (0.4478, 0.8262)             # gamma of layers 1, 2
_CT_A = (1.1258, math.pi / 4)        # rx mixer angle of layers 1, 2
_CT_EPS = 0.2579                     # in-sweep rx angle of the Clifford layer


def structure(info):
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    w = edge["w"]
    if k < 2:
        return [("rzz", 0, 1, -_CT_G[k] * w)]
    if w == 1.0:
        # exp(+i (pi/4) ZZ) = CZ (Sdg x Sdg) up to global phase: 1 cx, Clifford
        gates = [("cz", 0, 1), ("sdg", 0), ("sdg", 1)]
    else:
        gates = [("rzz", 0, 1, -0.5 * math.pi * w)]
    return gates + [("rx", 0, _CT_EPS), ("rx", 1, _CT_EPS)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    if k < 2:
        return [("rx", 0, _CT_A[k])]
    return []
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


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        g, b, k = YY3
        return list(g) + list(b) + list(k)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
