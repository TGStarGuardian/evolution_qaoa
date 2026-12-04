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
    gamma = theta[layer["index"]]
    w = edge["w"]
    k = layer["index"]
    p = layer["p"]
    if k == p - 1 and len(theta) > 2 * p + 2:
        # Final layer: gamma = pi/2 exactly, exp(+i (pi/4) ZZ) == CZ . (Sdg x Sdg): ONE cx, zero T.
        # rx(2 alpha) on both endpoints interleaved after each edge (conditional bit flips).
        d = theta[2 * p + 2]
        ph = "sdg" if w >= 0 else "s"
        return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, 2.0 * d), ("rx", 1, 2.0 * d)]
    kap = theta[2 * p + k] * w if len(theta) > 2 * p + k else 0.0
    if kap != 0.0:
        # RZZ and a YY pair-flip sharing ONE cx pair.
        # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); the S frame turns XX into YY.
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, kap), ("rz", 1, -gamma * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
    return [("rzz", 0, 1, -gamma * w)]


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
# Gridsynth-island angles: each angle is moved (by < 0.035 rad, inside the flat AR basin of the
# Wurtz-Lykov angles) to the centre of a nearby interval where the eps = 1e-3 Clifford+T
# synthesis of the compiled rz is short. Compiled rz angles: -gamma (rzz) and pi + 2*beta (rx).
# T per rotation: gammas 28, 28, 22 (was 30, 32, 34); betas 22, 22, 22 (was 34, 36, 30).
# p = 3: angles re-optimised jointly with the final-layer YY angle (last entry) on random
# n = 12 3-regular graphs (statevector, triangle damping included).
FIXED = {
    1: ([0.616], [0.393], 0.0),
    2: ([0.488, 0.898], [0.555, 0.293], 0.0),
    3: ([0.503, 0.7083, math.pi / 2], [0.5499, 0.3694, 0.0], 0.0),
}

# p = 3 with a YY term in layer 2 (kappa) and a CZ local-search final layer (alpha = d3);
# layout: gammas, betas, kappa_1, kappa_2, alpha_3. Tuned by exact n = 12 simulation.
# Closing refocusing rotation: beta_3 != 0 applies a weak global X after the conditional-flip
# CZ layer (no cx). Joint re-optimisation by exact n = 12 statevector simulation.
CZLS = ([0.4917, 0.7571, math.pi / 2], [0.5731, 0.3655, 0.05], [0.0, 0.1814, 0.0], 0.1239)


def schedule(info, oracle):
    if info["p"] == 3:
        g, b, k, d = CZLS
        return list(g) + list(b) + list(k) + [d]
    gammas, betas, a_yy = FIXED[info["p"]]
    return list(gammas) + list(betas) + [a_yy]
# EVOLVE-BLOCK-END
