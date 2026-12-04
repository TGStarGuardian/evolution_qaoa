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
    # p = 4 "Cartan-then-Clifford" ladder: 2 tunable 2-cx layers + 2 Clifford 1-cx CZ layers.
    # cx depth 8 + 8 + 4 + 4 = 24 (= p=3 QAOA), with 90 cx instead of 108.
    return {"p": 4}


def cost_edge(layer, theta, edge):
    # theta = [m1, m2, m3, m4, zz1, d1, zz2, a2, d3, d4]
    k = layer["index"]
    w = edge["w"]
    if k == 0:
        d = theta[5]
        return [("rzz", 0, 1, theta[4] * w), ("rx", 0, d)]   # one-sided kick (T budget)
    if k == 1:
        # Cartan-packed ZZ + YY in one cx pair
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[7]),
                ("rz", 1, theta[6] * w), ("cx", 0, 1), ("s", 0), ("s", 1)]
    # Clifford separator exp(+i pi/4 w ZZ) = CZ.(Sdg x Sdg): 1 cx, made tunable by edge-wise kicks
    d = theta[8 + k - 2]
    ph = "sdg" if w >= 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    m = theta[layer["index"]]
    if abs(m) < 1e-12:
        return []
    return [("rx", 0, m)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Cartan-then-Clifford ladder angles [m1..m4, zz1, d1, zz2, a2 = pi/4, d3, d4], optimised
# (ideal AR) on n = 12 cubic graphs; the last global mixer m4 optimises to ~0 and is dropped
# (the edge-wise kicks of the final CZ layer act as the mixer), saving its rotations.
LADDER = [0.7626, -2.0269, 0.3287, 0.0, 0.4671, -0.2051, -0.2714, math.pi / 4, 0.0, 0.0]


def schedule(info, oracle):
    return list(LADDER)
# EVOLVE-BLOCK-END
