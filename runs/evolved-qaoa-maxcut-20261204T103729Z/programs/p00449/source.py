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


# Clifford entangler ladder: ZZ angles (G0, pi/2, pi/2); layers 1 and 2 are 1-cx CZ passes.
# All mixing is done by X kicks on both endpoints after every edge gate (colour-interleaved),
# so the only free parameters past layer 0 are single-qubit and nearly noise-free.
G0 = math.pi / 4                     # lattice angle: 1 T, pays for the YY rotation
K0 = 0.1
KICKS = (0.5025, 0.5025, 0.2535)     # 22-T islands
# Last-kick trim: a per-node rx applied after each edge pass. It merges with the node's LAST
# interleaved kick of that pass (zero cx, zero extra rotations): the kick that closes a pass is
# not sandwiched between entanglers and wants a smaller angle. Merged angles: 0.5025 (layer 0),
# 0.3275 (layer 1, 22-T island), exactly 0 (layer 2: the closing kick is cancelled, saving T).
TRIMS = (0.0, -0.175, -KICKS[2])


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    kick = KICKS[k]
    tail = [("rx", 0, kick), ("rx", 1, kick)]
    if k == 0:
        # exp(+i G0 w ZZ/2) * exp(-i K0 w YY/2): same 2 cx
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1),
                ("rx", 0, K0 * w), ("rz", 1, -G0 * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)] + tail
    if abs(abs(w) - 1.0) > 1e-9:
        return [("rzz", 0, 1, -(math.pi / 2) * w)] + tail
    if w > 0:
        # exp(+i (pi/4) ZZ) = CZ (Sdg x Sdg): 1 cx, Clifford
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1)] + tail
    return [("cz", 0, 1), ("s", 0), ("s", 1)] + tail


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    trim = TRIMS[min(layer["index"], 2)]
    if trim == 0.0:
        return []
    return [("rx", 0, trim)]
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
YY3 = ([0.4667, math.pi / 4, math.pi / 2], [0.5557, math.pi / 8, 0.1], [0.0, 0.175, 0.0])


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        g, b, k = YY3
        return list(g) + list(b) + list(k)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
