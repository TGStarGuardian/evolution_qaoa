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
    # layer 1 runs in the Hadamard frame: H^n |+>^n = |0>^n, so no initial gate at all
    return []


def initial_edge(theta, edge):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START ansatz
def structure(info):
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    w = edge["w"]


    # frustration flag: an edge inside a triangle uses its own (fixed) angle offsets theta[8:12]
    t = 1.0 if edge["triangles"] > 0 else 0.0
    if k == 0:
        d = theta[4] + t * theta[9]
        # Hadamard frame: RZZ -> RXX = cx.rx.cx (2 cx), rx kicks -> virtual (noise-free) rz kicks
        return [("cx", 0, 1), ("rx", 0, (theta[3] + t * theta[8]) * w), ("cx", 0, 1),
                ("rz", 0, d), ("rz", 1, d)]
    if k == 1:
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[6]),
                ("rz", 1, (theta[5] + t * theta[10]) * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    d = theta[7] + t * theta[11]
    ph = "sdg" if w >= 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    # triangle vertices get their own mixer angles (offsets theta[12:15])
    t = 1.0 if node["triangles"] > 0 else 0.0
    a = theta[layer["index"]] + t * theta[12 + layer["index"]]
    if layer["index"] == 0:
        # mixer of the Hadamard-frame layer is a virtual rz; the H returns to the Z frame
        return [("rz", 0, a), ("h", 0)]
    return [("rx", 0, a)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
M = [1.07486, -1.95548, 0.26235]
ZZ1, D1 = 0.5025, -0.26304
ZZ2, A2 = -0.25382, math.pi / 4
D3 = 0.0895
# Triangle (odd-cycle) offsets: edges in a triangle [dZZ1, dD1, dZZ2, dD3], triangle vertices [dM1..3].
# Every shifted rotation is snapped onto a 22-T gridsynth island so the T-count does not grow:
# triangle ZZ1 -> 0.3846, merged last-kick+mixer of triangle vertices -> 0.6941 (layer 1), 0.5024 (layer 3).
# Kick offsets stay 0: a triangle vertex's merged rotation must not depend on which edge comes last.
TRI_E = [-0.1179, 0.0, 0.0, 0.0]
TRI_N = [-0.11772, 0.0, 0.15055]


def schedule(info, oracle):
    return list(M) + [ZZ1, D1, ZZ2, A2, D3] + TRI_E + TRI_N
# EVOLVE-BLOCK-END
