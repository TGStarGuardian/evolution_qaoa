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
    k0 = Q
    if w > 0:
        g = [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, k0)]
    else:
        g = [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, k0)]
    return g
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, k0), ("rx", 1, k1)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, k0), ("rx", 1, k1)]


def mixer_edge(layer, theta, edge):
    return []


# Frustration-graded readout rotation (new): after the last CZ sweep every vertex gets one
# extra X rotation chosen by its LOCAL triangle count t (0, 1, >=2). It merges with that
# vertex's last interleaved kick (no extra gate, no cx). Physics: the CZ sweep's kicks are
# tuned for the average vertex; tree-like vertices (t = 0) end slightly over-flipped, while
# triangle vertices sit on frustrated odd loops whose spins are under-rotated by the sweep and
# need a larger final flip amplitude. READOUT = angle for t = 0, 1, >=2 (exact-simulation
# optimum on random n = 12 cubic graphs; t >= 2 value nudged to a low-T island of the merged rz).
READOUT = (-0.1075, 0.0, 0.1575)


def mixer_node(layer, theta, node):
    if layer["index"] != layer["p"] - 1:
        return []
    a = READOUT[min(node.get("triangles", 0), 2)]
    return [("rx", 0, a)] if a != 0.0 else []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles (no oracle calls), order
#   (kick1, post1, pre1,  kick2, post2, pre2,  kick3).
# kick = X kick on the control after a word gate; post = kick + c on the target (c cancels the
# word's RX by-product); pre = c on the target before the gate; kick3 = kick after each CZ.
# Ideal values: kicks (0.499, 0.390, 0.261), c1 = 1.8557, c2 = 0.9553 (exact-simulation optimum
# on random 12-node cubic graphs). The AR landscape is flat to ~1e-3 within +-0.03 rad, so each
# angle sits on the nearest 22-T gridsynth island (eps = 1e-3) of its compiled rz angle.
# (..., kick3 on local qubit 1, kick3 on local qubit 0); both on 22-T islands of rz(k - pi).
ANGLES = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 0.9230, 0.2630, 0.2535)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
