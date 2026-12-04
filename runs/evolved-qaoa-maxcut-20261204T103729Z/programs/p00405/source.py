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
    # triangle edges: shorter loops, damp the phase (local, label-free rule)
    t = edge.get("triangles", 0)
    if t:
        gamma = gamma * (1.0 - 0.08 * min(t, 2))
    w = edge["w"]
    k = layer["index"]
    if k == layer["p"] - 1 and len(theta) > 2 * layer["p"]:
        # Final layer: ZZ phase and a YY rotation sharing ONE cx pair.
        # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); the S frame turns XX into YY.
        a = theta[2 * layer["p"]] * w
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, a), ("rz", 1, -gamma * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
    return [("rzz", 0, 1, -gamma * w)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)),
# moved onto low-T gridsynth islands and re-optimised jointly with the final-layer YY angle.
FIXED = {
    1: ([0.616], [0.393], 0.0),
    2: ([0.488, 0.898], [0.555, 0.293], 0.0),
    3: ([0.4062, 0.8118, 0.93355], [0.5931, 0.4383, 0.22805], 0.07935),
}

# Gated two-point branch test on the final-layer YY strength (the one angle whose per-instance
# optimum changes between cubic graphs; gamma / beta rescalings are flat to <= 0.001 AR).
# Strong branch a_yy = 0.156 sits on a 30-T island (default 0.07935: 22 T) -> T budget still met.
A_STRONG = 0.156
GATE = 0.0040      # ~1 sigma of the difference of two 1024-shot estimates of E[cut] / sum|w|


def schedule(info, oracle):
    gammas, betas, a_yy = FIXED[info["p"]]
    base = list(gammas) + list(betas) + [a_yy]
    if info["p"] != 3 or info.get("oracle_budget", 0) < 2 or info.get("kind") != "3reg":
        return base
    strong = list(gammas) + list(betas) + [A_STRONG]
    try:
        f_strong = oracle(strong)
        f_base = oracle(base)
    except Exception:
        return base
    if f_strong is None or f_base is None:
        return base
    return strong if (f_strong - f_base) > GATE else base
# EVOLVE-BLOCK-END
