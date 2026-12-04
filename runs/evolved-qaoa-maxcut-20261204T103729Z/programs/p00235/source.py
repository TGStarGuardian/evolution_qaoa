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


Q = math.pi / 4
# MIXED-FRAME ("virtual mixer") ansatz. rz is virtual/error-free on this hardware while every X
# kick costs 2 noisy sx. Layer 0 is a Clifford+T "T-word" ZZ separator in the usual Z frame
# (CX.[RZ(Q) RX(3Q) RZ(Q)]_t.CX = RX_t(x) exp(-i 0.548 ZZ/2) RX_t(x), 3 T, by-products cancelled
# by pre/post). mixer_node of layer 0 then applies ONE Hadamard per qubit: from there on the
# problem basis is X, the phase separator is exp(+i g XX/2) = CX.RX_c(-g).CX and every
# interleaved mixer kick is a virtual RZ (zero sx, zero error). Layer 2 is the 1-cx Clifford
# closing exp(+i pi/4 XX) = H_c CX H_c . (SXdg x SXdg); a final H returns to the Z basis.


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    unit = abs(abs(w) - 1.0) < 1e-9
    s = 1.0 if w > 0 else -1.0
    if k == 0:
        kick, post, pre = theta[0], theta[1], theta[2]
        if not unit:
            return [("rzz", 0, 1, -G0 * w), ("rx", 0, kick), ("rx", 1, kick)]
        return [("rx", 0, pre), ("cx", 1, 0),
                ("rz", 0, s * Q), ("rx", 0, 3 * Q), ("rz", 0, s * Q),
                ("cx", 1, 0), ("rx", 0, post), ("rx", 1, kick)]
    if k == 1 or not unit:
        g = theta[3] if k == 1 else math.pi / 2
        kick = theta[4] if k == 1 else theta[5]
        return [("cx", 1, 0), ("rx", 1, -g * w), ("cx", 1, 0), ("rz", 0, kick), ("rz", 1, kick)]
    kick = theta[5]
    r = "sxdg" if w > 0 else "sx"
    return [("h", 0), ("cx", 0, 1), ("h", 0), (r, 0), (r, 1), ("rz", 0, kick), ("rz", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    if layer["index"] == 0 or layer["index"] == layer["p"] - 1:
        return [("h", 0)]
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# (kick1, post1, pre1 | g2, kick2 | kick3): layer-0 angles as for the T-word gate (post1 on the
# T lattice), g2/kick2/kick3 on 22-T gridsynth islands; no oracle calls.
G0 = 0.5480284
ANGLES = (0.5025, 3 * math.pi / 4, 1.8245, 1.0685, 0.3850, 0.2630)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
