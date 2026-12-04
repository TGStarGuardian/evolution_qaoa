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


KICKS = (0.5025, 0.5025, 0.2535)     # colour-interleaved rx kicks after every edge gate
KAPPA0 = 0.0                        # YY pair-flip in layer 0, sharing the ZZ cx pair
TRIMS = (0.0, -0.175, -KICKS[2])     # merge into each node's last kick of the pass
G0 = 0.6375


def cost_edge(layer, theta, edge):
    # Clifford CZ ladder (layers 1, 2 are 1-cx) with X kicks between edge-colour passes;
    # layer 0 is exp(+i G0 w ZZ/2) exp(-i kappa w YY/2) in the same 2 cx as a plain RZZ.
    k = min(layer["index"], 2)
    w = edge["w"]
    kick = KICKS[k]
    tail = [("rx", 0, kick), ("rx", 1, kick)]
    if k == 0:
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1),
                ("rx", 0, KAPPA0 * w), ("rz", 1, -G0 * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)] + tail
    if abs(abs(w) - 1.0) > 1e-9:
        return [("rzz", 0, 1, -(math.pi / 2) * w)] + tail
    if w > 0:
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
def schedule(info, oracle):
    return [0.0]
# EVOLVE-BLOCK-END
