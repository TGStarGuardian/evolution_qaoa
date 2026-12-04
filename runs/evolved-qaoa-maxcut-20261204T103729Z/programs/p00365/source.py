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
    # 4 passes (double Clifford closure) exceed the T budget at n <= 12; use it only for larger n
    return {"p": 4 if info.get("n", 0) > 12 else 3}


Q = math.pi / 4
# Layers 0, 1: Clifford+T "T-word" phase separators (2 cx, every gate of the word on the
# pi/4 lattice): CX.[RZ(aQ) RX(bQ) RZ(aQ)]_t.CX = RX_t(x).exp(-i g ZZ/2).RX_t(x), non-lattice g.
# Layers 2, 3: DOUBLE Clifford closure. Each is a 1-cx CZ.(Sdg x Sdg) = exp(+i pi/4 ZZ) followed
# by X kicks on both endpoints. Two quarter-turn ZZ layers with no kicks would compose to a
# Pauli (ZZ) and vanish under Z measurement, so the second CZ pass is a pure "Clifford echo":
# all its non-trivial action comes from the small kicks it brackets, i.e. it re-uses the
# Clifford entangler as a second Trotter sweep of the mixer at only 1 cx per edge.
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2, math.pi / 2)
# Frustration-graded mixer sub-step: extra X kick on the control after a T-word on an edge
# that lies in a triangle (per word layer). The word and its target-side by-product
# cancellation are unchanged; only the control's Trotter sub-step of the mixer grows.
TRI_KICK = (0.051, 0.0)
CL_PRE = 0.1


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 3)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        a = theta[3 * k] if k < 2 else theta[4 + k]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        if k == 1:
            pre = 3 * Q - post
        else:
            # complementary-angle rule: a control kick followed by the next word's target
            # pre-rotation merges to exactly rx(3pi/4) (1 T); post is pinned to 3pi/4 too
            post = 3 * Q
            pre = 3 * Q - kick
        if edge.get("triangles", 0) > 0:
            kick += TRI_KICK[k]
        a, b = WORDS[k]
        s = 1.0 if w > 0 else -1.0
        t, c = (1, 0) if k == 0 else (0, 1)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    kick = theta[4 + k] - CL_PRE
    if w > 0:
        return [("rx", 0, CL_PRE), ("rx", 1, CL_PRE), ("cz", 0, 1), ("sdg", 0), ("sdg", 1),
                ("rx", 0, kick), ("rx", 1, kick)]
    return [("rx", 0, CL_PRE), ("rx", 1, CL_PRE), ("cz", 0, 1), ("s", 0), ("s", 1),
            ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# (kick1, post1, pre1, kick2, post2, pre2, kick3, kick4): exact-simulation optimum of the
# 4-pass ansatz on random 12-node cubic graphs (ideal AR 0.918 vs 0.908 for 3 passes).
ANGLES4 = (0.5053, 2.4081, 1.8344, 0.4567, 1.4466, 0.8906, 0.2723, 0.0931)
# 3-pass angles on 22-T gridsynth islands (single Clifford closure, T-budget compliant)
# post1 and pre1 are overridden in cost_edge by the lattice sum rules (3pi/4, 3pi/4 - kick1)
ANGLES3 = (0.5025, 3.0 * math.pi / 4.0, 3.0 * math.pi / 4.0 - 0.5025, 0.3850, 1.3740, 0.9230, 0.2630)


def schedule(info, oracle):
    return list(ANGLES4 if info["p"] >= 4 else ANGLES3)
# EVOLVE-BLOCK-END
