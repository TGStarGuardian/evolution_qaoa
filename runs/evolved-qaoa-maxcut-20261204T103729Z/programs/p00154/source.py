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
    gamma = theta[layer["index"]]
    # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
    return [("rzz", 0, 1, -gamma * edge["w"])]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.435, math.pi / 4, 0.913], [0.554, math.pi / 8, 0.223]),
}


PROBE_DELTA = 0.15   # mirrored relative change of all mixer angles in the two probe calls
SERVO_GAIN = 4.0     # t* = SERVO_GAIN * (y(+delta) - y(-delta)), from the mean curvature
SERVO_CLIP = 0.25


def _scaled(gammas, betas, t):
    return list(gammas) + [b * (1.0 + t) for b in betas]


def schedule(info, oracle):
    gammas, betas = FIXED[info["p"]]
    base = list(gammas) + list(betas)
    if info.get("oracle_budget", 0) < 2 or info.get("weighted"):
        return base
    try:
        y_plus = float(oracle(tuple(_scaled(gammas, betas, PROBE_DELTA))))
        y_minus = float(oracle(tuple(_scaled(gammas, betas, -PROBE_DELTA))))
    except Exception:
        return base
    diff = y_plus - y_minus
    if not math.isfinite(diff):
        return base
    t = min(SERVO_CLIP, max(-SERVO_CLIP, SERVO_GAIN * diff))
    return _scaled(gammas, betas, t)
# EVOLVE-BLOCK-END
