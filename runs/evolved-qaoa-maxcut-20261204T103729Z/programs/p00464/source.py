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
# pass k < 2: T-word (a, b) on the target between the two cx; (pre, post) = lattice-only frame
# shifts on the target (multiples of pi/4): the by-product RX_t(x) of the word is deliberately left
# uncancelled, its non-lattice remainder is the target's mixer kick.
WORDS = ((1, 3), (3, 2))
FRAME = ((2, 3), (1, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(w - 1.0) > 1e-9:
        # weighted / negative edge: generic fractional phase with symmetric interleaved kicks
        a = theta[k] if k < 2 else theta[2]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        a, b = WORDS[k]
        pre, post = FRAME[k]
        # role alternation: pass 0 targets local qubit 1, pass 1 targets local qubit 0
        t, c = (1, 0) if k == 0 else (0, 1)
        return [("rx", t, pre * Q), ("cx", c, t),
                ("rz", t, a * Q), ("rx", t, b * Q), ("rz", t, a * Q),
                ("cx", c, t), ("rx", t, post * Q), ("rx", c, theta[k])]
    # Clifford closing pass: exp(+i pi/4 ZZ) = CZ.(Sdg x Sdg), one cx, with interleaved kicks
    return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, theta[2]), ("rx", 1, theta[3])]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    if layer["index"] == 0:
        return [("rx", 0, theta[4])]
    if layer["index"] == layer["p"] - 1 and theta[5] != 0.0:
        # readout-edge counter-rotation: partially un-does each qubit's last, unconditioned kick
        return [("rx", 0, theta[5])]
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# (control kick pass 1, control kick pass 2, CZ-pass kick on local qubit 0, on local qubit 1,
#  node mixer after pass 1). Exact-simulation optimum on random 12-node cubic graphs with the
# lattice frame shifts FRAME fixed; no oracle calls.
# Each angle then moved (< 0.016 rad, ideal AR unchanged) onto low-T gridsynth islands of the compiled rz.
# Appended theta[5]: readout-edge counter-rotation after the CZ pass (negative: takes back part of
# each qubit's last, unconditioned kick; merges into the final synthesised rotation, zero extra T).
# Joint exact-simulation re-optimisation on random 12-node cubic graphs with theta[5] included:
# held-out ideal AR 0.9155 (parent angles 0.9095).
# Role-alternating orientation (pass 0 target = local qubit 1): joint exact-simulation re-optimisation.
ANGLES = (0.5464, 0.4040, 0.3715, 0.2695, 0.2275, -0.1556)


def schedule(info, oracle):
    return list(ANGLES)
# EVOLVE-BLOCK-END
