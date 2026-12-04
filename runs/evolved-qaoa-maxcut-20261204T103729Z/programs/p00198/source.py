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
# a_1 = a_2 = pi/4 (1 T each), a_3 = 0 (Clifford); gamma/eps kept from the T-friendly parent values.
# Hybrid-depth interleaving: eps_1 = 0 (layer 1 is plain QAOA, no kicks); the T saved on
# 24 layer-1 kick rotations pays for continuous layer-end mixers a_1, a_2 and a nonzero a_3
# (so the closing CZ layer is no longer followed by nothing).
# Free angles sit on low-T gridsynth islands (22-28 T); a_2 snaps to pi/4 (1 T) at no AR cost.
# T re-allocation: gamma_2 = pi/4 (1 T per edge) funds layer-1 interleaved kicks eps_1 = 0.06.
CI3 = ([0.352, math.pi / 4, 0.0], [0.06, 0.2535, 0.3845], [1.0858, math.pi / 4, 0.1966])


def schedule(info, oracle):
    g, e, a = CI3
    return list(g) + list(e) + list(a)
# EVOLVE-BLOCK-END
