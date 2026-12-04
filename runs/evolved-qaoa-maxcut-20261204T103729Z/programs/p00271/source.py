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
# Layers 0 and 1: "T-word" phase separators. Exact identity (target = local qubit 1):
#   CX . [RZ(a Q) RX(b Q) RZ(a Q)]_t . CX  =  RX_t(x) . exp(-i g ZZ/2) . RX_t(x)
# with a NON-lattice effective angle g although every gate of the word is Clifford+T:
#   (a, b) = (1, 3): g = 0.5480, x = 1.2859      (a, b) = (3, 2): g = pi/3, x = 2.1863
# The RX_t(x) by-products (and the sign of g) are cancelled by X rotations on the target,
# c = pi - x before and after the cx pair; these merge into the neighbouring kicks, so each
# edge gate costs 2 cx + 3 T and no synthesised rotation.
# Layer 2: gamma = pi/2 exactly, exp(+i pi/4 ZZ) = CZ.(Sdg x Sdg): one cx per edge, Clifford.
# After EVERY edge gate both endpoints get a small X kick (mixer interleaved between the
# colour classes: 12 Trotter sub-steps instead of 3 layers); there is no separate mixer layer.
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        # weighted edge: generic fractional phase with the same interleaved kicks
        a = theta[6] if k == 2 else theta[3 * k]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        a, b = WORDS[k]
        s = 1.0 if w > 0 else -1.0
        t, c = (0, 1) if k == 0 else (1, 0)  # roles flipped relative to the old assignment
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    kick = theta[6]
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, kick), ("rx", 1, kick)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    # "Seam rotation": one extra X rotation per qubit at the end of pass k. It merges with the
    # kick already on the wire (and the next pre-rotation): no extra cx, rotation or depth, but
    # the seam between two phase separators and the final read-out rotation get their own angle.
    k = min(layer["index"], 2)
    m = theta[7 + k] if len(theta) > 7 + k else 0.0
    if m == 0.0:
        return []
    return [("rx", 0, m)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles (no oracle calls), order
#   (kick1, post1, pre1,  kick2, post2, pre2,  kick3).
# kick = X kick on the control after a word gate; post = kick + c on the target (c cancels the
# word's RX by-product); pre = c on the target before the gate; kick3 = kick after each CZ.
# Ideal values: kicks (0.499, 0.390, 0.261), c1 = 1.8557, c2 = 0.9553 (exact-simulation optimum
# on random 12-node cubic graphs). The AR landscape is flat to ~1e-3 within +-0.03 rad, so each
# angle sits on the nearest 22-T gridsynth island (eps = 1e-3) of its compiled rz angle.
# post1 = kick1 + c1 sits exactly on the T lattice: 0.4999 + 1.8557 = 2.3556 ~ 3*pi/4, so the
# merged target rotation after each layer-0 word is a single T instead of a synthesised angle.
# Seam rotations (m1, m2, m3) appended: exact-simulation optimum (0.064, 0.100, -0.088) with
# kick3 = 0.304, moved to common low-T islands of the merged angles (cost depends on angle mod
# pi/2): kick3 = 0.2949 (22 T); kick3 + m3 = 0.1970 (22 T); post2 + m2 and kick2 + m2 both 22 T
# at m2 = 0.1172; post1 + m1 and post1 + m1 + pre2 both 22 T at m1 = 0.0593.
ANGLES = (0.5025, 3 * math.pi / 4, 1.8245, 0.3850, 1.3740, 0.9230, 0.2949,
          0.0593, 0.1172, 0.1970 - 0.2949)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
