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
    d = theta[1 + 2 * k]
    if k == 0:
        # Entangling "seed" layer: a single YY rotation per edge (2 cx, one rotation) followed by the
        # Pauli Z x Z (= rzz(pi), free), instead of a ZZ phase separator.
        # cx (rx on control) cx = exp(-i a XX/2); the S frame turns XX into YY; S.Z = Sdg.
        gates = [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[0] * w), ("cx", 0, 1),
                 ("sdg", 0), ("sdg", 1)]
    else:
        # Clifford phase separator gamma = pi/2: exp(+i (pi/4) ZZ) == CZ . (Sdg x Sdg), ONE cx, zero T.
        ph = "sdg" if w >= 0 else "s"
        gates = [("cz", 0, 1), (ph, 0), (ph, 1)]
    # colour-interleaved kick on both endpoints (neighbour-conditioned flips once commuted through
    # the later entanglers of the same layer). Frustration-aware: edges on a triangle (where the
    # Clifford quarter-turn phases cannot all be satisfied) get a larger conditioned-flip kick.
    if edge.get("triangles", 0) > 0 and len(theta) > 7 + k:
        d = d + theta[7 + k]
    if d != 0.0:
        gates += [("rx", 0, d), ("rx", 1, d)]
    return gates


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    m = theta[2 + 2 * k]
    # frustrated (triangle) nodes get a triangle-conditioned mixer offset (layers 2, 3 only;
    # layer 1's mixer stays at the Clifford value pi/2)
    if k > 0 and node.get("triangles", 0) > 0 and len(theta) > 9 + k:
        m = m + theta[9 + k]
    if m == 0.0:
        return []
    return [("rx", 0, m)]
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


# "Seed-and-sweep" schedule: ONE YY-rotation layer with interleaved kicks, then TWO Clifford CZ
# sweeps (1 cx per edge each) with interleaved kicks: 4 cx per edge in total (72 cx at n = 12,
# cx depth 16) instead of 6 (108). theta = [YY, D1, M1, D2, M2, D3, M3]; M1 = pi/2 is Clifford.
# Angles from exact-simulation optimisation on random n = 12 cubic graphs.
# Frustration-aware version: theta = [YY, D1, M1, D2, M2, D3, M3, cD1, cD2, cD3, cM2, cM3],
# cD_k = kick offset on triangle edges, cM_k = mixer offset on triangle nodes. Joint
# exact-simulation optimum on random n = 12 cubic graphs (held-out ideal AR +0.003 vs parent),
# then every effective kick/mixer angle moved (<= 8e-3 rad) to a low-T gridsynth island.
SWEEP = [3 * math.pi / 4, -2.62566, math.pi / 2, 0.52194, -0.25379, 0.21864, -0.21908,
         0.04908, 0.04199, 0.06324, 0.05719, 0.04145]


def schedule(info, oracle):
    return list(SWEEP)
# EVOLVE-BLOCK-END
