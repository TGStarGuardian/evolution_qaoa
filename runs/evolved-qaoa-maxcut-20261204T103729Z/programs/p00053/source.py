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
# Colour-Trotterised QAOA with a Clifford closing layer.
# theta = [gamma_1..gamma_p, beta_1..beta_p, a_1..a_p]
#  - every edge gate exp(+i gamma ZZ/2) is followed by a partial mixer kick rx(a_k) on BOTH
#    endpoints, so the X mixing is interleaved between the edge-colour classes (a Trotterised
#    cost/mixer sequence inside each layer, at zero extra cx);
#  - a cost angle equal to pi/2 is Clifford: exp(i pi/4 ZZ) = CZ (Sdg x Sdg) up to phase, which
#    compiles to ONE cx instead of two and costs no T.
HALF_PI = math.pi / 2


def structure(info):
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    p = layer["p"]
    w = edge["w"]
    g = theta[k] * w
    a = theta[2 * p + k] if len(theta) > 2 * p + k else 0.0
    if abs(g - HALF_PI) < 1e-12:
        gates = [("cz", 0, 1), ("sdg", 0), ("sdg", 1)]
    else:
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
        gates = [("rzz", 0, 1, -g)]
    if a != 0.0:
        gates += [("rx", 0, a), ("rx", 1, a)]
    return gates


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    if beta == 0.0:
        return []
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)),
# kept for p != 3 (no interleaved kicks there).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}

# p = 3 colour-Trotterised schedule, optimised by exact simulation on random n = 12 cubic graphs.
# Clifford+T placement (only gamma_1, a_2, a_3 and the small beta_2, beta_3 are generic):
#   layer 1: generic gamma_1; kicks a_1 = pi/4 (1 T each); beta_1 = -pi/8 so a node's last kick
#            and its mixer cancel exactly (rx(pi/4) rx(-pi/4) = 1);
#   layer 2: gamma_2 = pi/4 (1 T per edge); generic kicks a_2;
#   layer 3: gamma_3 = pi/2 -> Clifford CZ layer (1 cx per edge, 0 T); generic kicks a_3.
P4 = math.pi / 4
CT3 = ([0.261, P4, math.pi / 2],
       [-math.pi / 8, -0.0123, -0.1111],
       [P4, 0.4734, 0.4143])


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        g, b, a = CT3
        return list(g) + list(b) + list(a)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
