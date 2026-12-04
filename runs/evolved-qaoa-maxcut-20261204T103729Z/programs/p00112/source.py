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
    # theta = (m_1, m_2, m_3, zz_1, yy_1, d_1, zz_2, yy_2, d_3)
    # Every layer spends its cx budget on a full two-body generator plus interleaved
    # single-qubit "Trotter-mixing" slices placed BETWEEN edge-colour classes (no extra cx):
    #   layer 1: ZZ + YY sharing ONE cx pair, then rx(d_1) on both endpoints after each edge;
    #   layer 2: ZZ + YY sharing ONE cx pair (Clifford+T YY angle pi/4);
    #   layer 3: Clifford CZ phase (1 cx, gamma = pi/2) with a ONE-SIDED interleaved rx(d_3)
    #   (only local qubit 0), whose saved T-count pays for the layer-1 YY rotations.
    # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); the S frame turns XX into YY.
    k = layer["index"]
    w = edge["w"]
    if k == 0:
        d = theta[5]
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[4] * w),
                ("rz", 1, theta[3] * w), ("cx", 0, 1), ("s", 0), ("s", 1),
                ("rx", 0, d), ("rx", 1, d)]
    if k == 1:
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[7]),
                ("rz", 1, theta[6] * w), ("cx", 0, 1), ("s", 0), ("s", 1)]
    d = theta[8]
    ph = "sdg" if w >= 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    return [("rx", 0, theta[layer["index"]])]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fully-interleaved 3-layer ansatz (90 cx, cx depth ~20): node mixers m_k, then
# zz_1, yy_1, d_1 (layer 1), zz_2, yy_2 = pi/4 (layer 2), d_3 (CZ layer 3).
# Jointly optimised by exact statevector simulation on random n = 12 cubic graphs, then each
# angle moved (<= 0.02 rad) to the centre of a low-T gridsynth island of its compiled rz.
M = [1.07555, -1.95583, 0.29488]
L1 = [0.50248, -0.04649, -0.26332]
L2 = [-0.29532, math.pi / 4]
D3 = 0.07903


def schedule(info, oracle):
    return list(M) + list(L1) + list(L2) + [D3]
# EVOLVE-BLOCK-END
