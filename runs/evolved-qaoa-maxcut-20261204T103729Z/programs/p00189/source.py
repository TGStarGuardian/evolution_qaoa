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
    alpha = theta[3 * p + k] if len(theta) > 3 * p + k else 0.0
    if alpha != 0.0:
        # Clifford "local-search" layer: gamma = pi/2 exactly, where the phase separator
        # exp(+i (pi/4) ZZ) == CZ . (Sdg x Sdg) costs ONE cx and zero T (instead of 2 cx + 1 rotation).
        # The mixer is interleaved: each endpoint gets rx(2 alpha) right after its edge, i.e. between
        # the edge-colour classes. Commuted through the later CZs of the layer these slices are
        # exp(-i alpha X_v Z_{later neighbours}): bit flips conditioned on the neighbours.
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1),
                ("rx", 0, 2.0 * alpha), ("rx", 1, 2.0 * alpha)]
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
    beta = theta[layer["p"] + layer["index"]]
    if beta == 0.0:
        return []
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}

# "Island algebra": the eps = 1e-3 gridsynth T-cost of rz(t) is invariant under t -> -t and
# t -> t + pi/2 (Clifford S), so a low-T island is a REDUCED angle r in [0, pi/4]; it can be used
# by any parameter whose compiled rz equals +-r modulo pi/2. Reduced islands (T per rotation):
ISL_28 = 0.0896     # 28 T
ISL_A = 0.19694     # 22 T
ISL_B = 0.26309     # 22 T
ISL_C = 0.38464     # 22 T
ISL_D = 0.45645     # 24 T

# theta = gammas, betas, kappas, alphas (see the ansatz block):
#   layer 1: ZZ(gamma_1) + NEW small YY pair-flip kappa_1 on the same cx pair, X mixer beta_1
#   layer 2: gamma_2 = pi/4, beta_2 = pi/8 (1 T each) + YY pair-flip kappa_2
#   layer 3: Clifford CZ phase separator (1 cx per edge) with interleaved kick alpha_3
# Compiled rz angles and their islands:
#   rz(-gamma_1)        -> gamma_1 = ISL_D                       (24 T)
#   rz(pi - 2 beta_1)   -> pi/2 - 2 beta_1 = ISL_C               (22 T)
#   rz(pi + kappa_1)    -> kappa_1 = ISL_28                      (28 T)
#   rz(pi + kappa_2)    -> kappa_2 = ISL_A                       (22 T)
#   rz(2 alpha_3 - pi), rz(pi/2 -+ 2 alpha_3) -> 2 alpha_3 = ISL_B  (22 T each)
# 102 synthesised rotations, ~2420 T at n = 12 (limit ~2930), 90 cx, cx depth ~20.
# The island combination was selected by exact simulation on random n = 12 cubic graphs.
GAMMAS = [ISL_D, math.pi / 4, math.pi / 2]
BETAS = [(math.pi / 2 - ISL_C) / 2.0, math.pi / 8, 0.0]
KAPPAS = [ISL_28, ISL_A, 0.0]
ALPHAS = [0.0, 0.0, ISL_B / 2.0]


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        return list(GAMMAS) + list(BETAS) + list(KAPPAS) + list(ALPHAS)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# (no oracle calls: zero classical overhead)
# EVOLVE-BLOCK-END
