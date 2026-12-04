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
    k = layer["index"]
    w = edge["w"]
    if layer["p"] != 3:
        return [("rzz", 0, 1, -theta[k] * w)]
    if k == 0:
        # small fractional phase, plain X mixer afterwards
        return [("rzz", 0, 1, -theta[0] * w)]
    if k == 1:
        # T-lattice phase gamma = pi/4 with colour-interleaved kicks on both endpoints
        d = theta[3]
        return [("rzz", 0, 1, -(math.pi / 4) * w), ("rx", 0, d), ("rx", 1, d)]
    # Clifford closing sweep gamma = pi/2: exp(+i pi/4 ZZ) == CZ.(Sdg x Sdg), ONE cx, zero T
    d = theta[4]
    if abs(abs(w) - 1.0) < 1e-9:
        ph = "sdg" if w > 0 else "s"
        return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]
    return [("rzz", 0, 1, -(math.pi / 2) * w), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    if layer["p"] != 3:
        return [("rx", 0, 2.0 * theta[layer["p"] + k])]
    # m_1, m_2 free; m_3 = -d_3 cancels the kick after each qubit's last CZ
    m = (theta[1], theta[2], -theta[4])[k]
    return [("rx", 0, m)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
# Gridsynth-island angles: each angle is moved (by < 0.035 rad, inside the flat AR basin of the
# Wurtz-Lykov angles) to the centre of a nearby interval where the eps = 1e-3 Clifford+T
# synthesis of the compiled rz is short. Compiled rz angles: -gamma (rzz) and pi + 2*beta (rx).
# T per rotation: gammas 28, 28, 22 (was 30, 32, 34); betas 22, 22, 22 (was 34, 36, 30).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.4107, 0.7962, 0.9335], [0.59305, 0.46675, 0.2512]),
}


# Graded-Clifford schedule: theta = [gamma_1, m_1, m_2, d_2, d_3]
# (gamma_2 = pi/4 and gamma_3 = pi/2 are hard-wired lattice phases; m_3 = -d_3).
GRADED = [0.3069, 0.9957, 0.4311, 0.2951, 0.4062]  # nudged (<0.01 rad) onto low-T gridsynth islands


def schedule(info, oracle):
    if info["p"] == 3:
        return list(GRADED)
    gammas, betas = FIXED[info["p"]]
    return list(gammas) + list(betas)
# EVOLVE-BLOCK-END
