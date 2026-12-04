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


def _clifford_zz(a):
    """exp(+i a ZZ/2) for a an odd multiple of pi/2, with ONE cx: CZ times S or S^dag on both
    qubits (up to global phase). Returns None if a is not such an angle."""
    m = a / (math.pi / 2.0)
    mr = round(m)
    if abs(m - mr) > 1e-9 or mr % 2 == 0:
        return None
    loc = "sdg" if mr % 4 == 1 else "s"
    return [("cz", 0, 1), (loc, 0), (loc, 1)]


def cost_edge(layer, theta, edge):
    k = layer["index"]
    p = layer["p"]
    gamma = theta[k]
    kappa = theta[2 * p + k] if len(theta) >= 3 * p else 0.0
    w = edge["w"]
    if kappa == 0.0:
        # Clifford rung: at gamma*w = pi/2 the MaxCut phase gate is CZ-equivalent -> 1 cx, not 2.
        cz = _clifford_zz(gamma * w)
        if cz is not None:
            return cz
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
        return [("rzz", 0, 1, -gamma * w)]
    # Two-axis rung: exp(+i gamma w ZZ/2) exp(-i kappa w YY/2) in the same two cx
    # (rz on the target = ZZ, rx on the idle control = XX, S-frame turns XX into YY).
    return [("sdg", 0), ("sdg", 1),
            ("cx", 0, 1), ("rz", 1, -gamma * w), ("rx", 0, kappa * w), ("cx", 0, 1),
            ("s", 0), ("s", 1)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}


# Graded-entangler ladder for p = 3 (jointly optimised on random n=12 cubic graphs, exact sim):
# layer 1 plain ZZ, layer 2 ZZ+YY, layer 3 Clifford ZZ at gamma = pi/2 (one cx per edge).
LADDER = ([0.461, 0.947, math.pi / 2],
          [0.570, 0.257, 0.183],
          [0.0, 0.170, 0.0])


def schedule(info, oracle):
    if info["p"] == 3:
        gammas, betas, kappas = LADDER
    else:
        gammas, betas = FIXED[info["p"]]
        kappas = [0.0] * info["p"]
    return list(gammas) + list(betas) + list(kappas)
# EVOLVE-BLOCK-END
