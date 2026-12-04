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
# Fully-lattice T-word QAOA. Layers 0 and 1 are 2-cx phase separators built ONLY from
# Clifford+T-lattice rotations: CX.[RZ(aQ) RX(bQ) RZ(aQ)]_t.CX = RX_t(x).exp(-i g ZZ/2).RX_t(x)
# with non-lattice g (word (1,3): g ~ 0.55, word (3,2): g = pi/3). Unlike earlier T-word
# programs, the pre/post target rotations are ALSO snapped to the lattice (3pi/4, pi/2 / pi/2,
# pi/4): consecutive post/pre pairs on a qubit merge into lattice rotations, so the only
# synthesised angles left in the whole circuit are the colour-interleaved control kicks
# (one per edge in word layers, two per edge in the Clifford CZ closure), all on 22-T islands.
WORDS = ((1, 3), (3, 2))
PREPOST = ((3 * Q, 2 * Q), (2 * Q, Q))   # (post, pre) per word layer, on the pi/4 lattice
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    kick = theta[k]
    if abs(abs(w) - 1.0) > 1e-9:
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, kick), ("rx", 1, kick)]
    if k < 2:
        post, pre = PREPOST[k]
        a, b = WORDS[k]
        s = 1.0 if w > 0 else -1.0
        t, c = (1, 0) if k == 0 else (0, 1)
        word = [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q)]
        # hidden XX channel: RX on the idle control between the CNOTs
        # = exp(-i kappa X_c X_t / 2), commuting with the word's ZZ; 0 extra cx.
        xx = theta[3 + k] if len(theta) > 3 + k else 0.0
        if xx != 0.0:
            word.append(("rx", c, s * xx))
        return word + [("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, kick), ("rx", 1, kick)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Control kicks (layer 0 word, layer 1 word, CZ closure), re-optimised by exact simulation on
# random 12-node cubic graphs with all word pre/post angles locked to the pi/4 lattice, then
# moved onto nearby 22-T gridsynth islands. Only 3 synthesised angle values in the circuit.
KICKS = (0.6278, 0.3278, 0.2977)
# Hidden-XX strengths for word layers 0 and 1 (exact-sim scan: layer 0 helps, layer 1 hurts).
XX_KAPPA = (0.12, 0.0)


def schedule(info, oracle):
    return list(KICKS) + list(XX_KAPPA)
# EVOLVE-BLOCK-END
