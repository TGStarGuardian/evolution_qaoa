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
    return {"p": 4}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    p = layer["p"]
    w = edge["w"]
    eps = theta[p + k]
    kappa = theta[3 * p + k] if len(theta) > 3 * p + k else 0.0
    if k >= 2 and w == 1.0:
        # exp(+i (pi/4) ZZ) = CZ (Sdg x Sdg) up to global phase: 1 cx, Clifford
        gates = [("cz", 0, 1), ("sdg", 0), ("sdg", 1)]
    elif kappa != 0.0:
        gamma = theta[k]
        # exp(+i gamma w ZZ/2) exp(-i kappa w YY/2) in the same 2 cx as a plain RZZ
        gates = [("sdg", 0), ("sdg", 1),
                 ("cx", 0, 1),
                 ("rx", 0, kappa * w), ("rz", 1, -gamma * w),
                 ("cx", 0, 1),
                 ("s", 0), ("s", 1)]
    else:
        gamma = theta[k] if k < 2 else math.pi / 2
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
# theta = [gamma_1, gamma_2, (unused), eps_1..3, a_1..3, kappa_1..3]
# a_1 = pi/4 (1 T), a_3 = 0 (Clifford); kappa_2 = small YY term sharing the cx pair of layer 2.
# p = 4 "double-Clifford tail": layers 3 and 4 are 1-cx CZ phase layers (gamma = pi/2).
# layer 4 has no interleaved kicks (eps_4 = 0), only a closing rx(a_4) on a 22-T island;
# a_2 is snapped to pi/4 (1 T) to pay for it.
CI3 = ([0.4559, 0.995, 0.0, 0.0], [0.3517, 0.385, 0.3279, 0.0],
       [math.pi / 4, math.pi / 4, 0.0, 0.1775], [0.0, 0.0, 0.0, 0.0])


def schedule(info, oracle):
    g, e, a, kk = CI3
    return list(g) + list(e) + list(a) + list(kk)
# EVOLVE-BLOCK-END
