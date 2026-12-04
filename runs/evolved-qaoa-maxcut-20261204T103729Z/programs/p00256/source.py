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
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase, followed by the
        # colour-interleaved kick on both endpoints (mixer Trotterised between the colour classes)
        d = theta[4 * p + k] if len(theta) > 4 * p + k else 0.0
        if d == 0.0:
            return [("rzz", 0, 1, -gamma * w)]
        return [("rzz", 0, 1, -gamma * w), ("rx", 0, d), ("rx", 1, d)]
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

# p = 3 with a YY pair-flip term in the middle layer (kappa_2), whose extra T cost is paid by
# snapping gamma_2 = pi/4 and beta_2 = pi/8 onto the Clifford+T grid (1 T per rotation).
# Free angles re-optimised by exact simulation on random n = 12 cubic graphs.
# Island-funded version: YY term in layers 2 AND 3. Every free angle sits at the centre of a
# low-T "island" of the eps = 1e-3 gridsynth cost of its compiled rz (islands are ~1e-3 rad wide,
# the AR landscape is flat on ~1e-2 rad), which pays for the 18 extra kappa_3 rotations:
#   rz(-gamma):      gamma_1 = 0.4565 (24 T), gamma_3 = 1.0555 (28 T)
#   rz(kappa - pi):  kappa_2 -> rz(-2.94465) (22 T), kappa_3 -> rz(-3.0520) (28 T)
#   rz(pi - 2 beta): beta_1 -> rz(2.0272) (24 T), beta_3 -> rz(2.75695) (22 T)
YY3 = ([0.4565, math.pi / 4, 1.0555],
       [(math.pi - 2.0272) / 2.0, math.pi / 8, (math.pi - 2.75695) / 2.0],
       [0.0, math.pi - 2.94465, math.pi - 3.0520])


# Two QAOA layers + one Clifford "local-search" layer (theta = gammas, betas, kappas, alphas):
#   layer 1: plain cost layer gamma_1 + X mixer beta_1
#   layer 2: gamma_2 = pi/4, beta_2 = pi/8 (1 T per rotation) + YY pair-flip term kappa_2
#   layer 3: gamma_3 = pi/2 done as CZ (ONE cx per edge, no rotation) with interleaved mixer alpha_3
# 90 cx instead of 108 (cx depth 20 instead of 24) and 84 synthesised rotations instead of 96.
# Angles: exact-simulation optimum on 14 random n = 12 cubic graphs, then moved (<= 0.025 rad,
# ideal AR -0.0006) to the centres of low-T islands of the eps = 1e-3 gridsynth cost:
#   rz(-gamma_1) = rz(-0.5025) (22 T);  rz(2 beta_1 - pi) = rz(-2.02725) (24 T)
#   rz(pi + kappa_2) = rz(3.318875) (22 T)
#   rz(2 alpha_3 - pi) = rz(-2.8785), rz(pi/2 -+ 2 alpha_3) (22 T each)
CZLS = ([0.5025, math.pi / 4, math.pi / 2],
        [(math.pi - 2.02725) / 2.0, math.pi / 8, 0.0],
        [0.0, 3.318875 - math.pi, 0.0],
        [0.0, 0.0, (math.pi - 2.8785) / 2.0])


# Fully interleaved schedule (theta = gammas, closing betas, kappas, alphas, kicks):
#   layer 1: rzz(gamma_1) + kick d_1 after every edge; closing rx chosen so that
#            (last kick + closing) = pi/4 EXACTLY -> the merged rotation on each qubit is one T gate
#   layer 2: gamma_2 = pi/4 (1 T per edge, no YY term) + kick d_2; last kick + closing = 0.69425
#   layer 3: CZ (gamma = pi/2, one cx) + kick a_3; last kick + closing = 0.1772 (negative closing)
# Exact-simulation optimum on random n = 12 cubic graphs, each free angle then moved (< 0.02 rad)
# to the centre of a 22-T gridsynth island of its compiled rz angle(s).
D1, D2, A3 = 0.25385, 0.2951, 0.3847
KICKS = ([0.35175, math.pi / 4, math.pi / 2],
         [(math.pi / 4 - D1) / 2.0, (0.69425 - D2) / 2.0, (0.1772 - A3) / 2.0],
         [0.0, 0.0, 0.0],
         [0.0, 0.0, A3 / 2.0],
         [D1, D2, 0.0])


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        return [x for part in KICKS for x in part]
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
