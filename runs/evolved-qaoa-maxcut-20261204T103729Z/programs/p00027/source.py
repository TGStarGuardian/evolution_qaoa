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
    # Hadamard frame: |+>^n becomes |0>^n, no gate needed (H is applied once before measurement).
    return []


def initial_edge(theta, edge):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START ansatz
def structure(info):
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    gamma = theta[k]
    phi = theta[2 * layer["p"] + k]
    # Hadamard frame (X <-> Z). One cx pair carries two commuting generators:
    #   rx on the control -> exp(+i gamma w XX/2)  = MaxCut phase separator in this frame
    #   rz on the target  -> exp(-i phi ZZ/2)      = pair-flip (XX) mixer along the edge, free in cx
    return [("cx", 0, 1), ("rx", 0, -gamma * edge["w"]), ("rz", 1, phi), ("cx", 0, 1)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    # Hadamard frame: the X mixer is a virtual (error-free) rz; leave the frame after the last layer.
    gates = [("rz", 0, 2.0 * beta)]
    if layer["index"] == layer["p"] - 1:
        gates.append(("h", 0))
    return gates
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, math.pi / 4, 0.937], [0.609, 0.459, 0.235]),
}

# ZZ+XX-per-cx-pair angles for p = 3. Every generic angle sits on a gridsynth-cheap angle
# (22-24 T at eps = 1e-3 instead of ~32); the middle gamma is pi/4 (1 T).
ZX3_GAMMA = [0.4564, math.pi / 4, 0.9427]      # rzz angles (gamma)
ZX3_BETA = [0.31405, 0.2512, 0.17595]          # rx mixer half-angles (rx angle = 2 beta)
ZX3_PHI = [0.2950, 0.2539, 0.1773]             # edge XX angles


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        return list(ZX3_GAMMA) + list(ZX3_BETA) + list(ZX3_PHI)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
