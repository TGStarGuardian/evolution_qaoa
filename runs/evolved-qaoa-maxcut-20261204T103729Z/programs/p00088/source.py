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
    p, k = layer["p"], layer["index"]
    gamma = theta[k]
    delta = theta[2 * p + k] if len(theta) > 2 * p + k else 0.0
    if abs(delta) < 1e-12:
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
        return [("rzz", 0, 1, -gamma * edge["w"])]
    # Cartan-packed gate exp(-i(-gamma w/2 ZZ + delta YY)): still exactly 2 cx.
    # (S x S) CX [RX_u(2 delta) RZ_v(-gamma w)] CX (Sdg x Sdg); S_u commutes through the controls.
    return [("sdg", 1), ("cx", 0, 1), ("ry", 0, 2.0 * delta), ("rz", 1, -gamma * edge["w"]),
            ("cx", 0, 1), ("s", 1)]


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


# Cartan-packed p=3 schedule: gamma2 = pi/4 and beta2 = pi/8 snapped to single-T angles to pay
# (in T-count) for the YY pair-flip angles delta2, delta3 (delta1 = 0: plain RZZ in layer 1).
# The free angles are nudged (<0.008 rad, AR cost < 1e-5) to values with low gridsynth T-count.
# T-island version: all compiled rz angles (gamma_k, pi - 2 delta_k, 2 beta_k +- pi) on low-T
# gridsynth islands (22/24/28 T) next to the joint optimum; gamma2 is free again and delta3 is on.
# 18*(24 + 22 + 28) + 18*(22 + 28) + 12*(24 + 22) = 2796 T <= 2928.
PACKED3 = ([0.4565, 0.6941, 0.9984], [0.5573, math.pi / 8, 0.1923], [0.0, 0.13145, 0.0633])


def schedule(info, oracle):
    if info["p"] == 3:
        g, b, d = PACKED3
        return list(g) + list(b) + list(d)
    gammas, betas = FIXED[info["p"]]
    return list(gammas) + list(betas)
# EVOLVE-BLOCK-END
