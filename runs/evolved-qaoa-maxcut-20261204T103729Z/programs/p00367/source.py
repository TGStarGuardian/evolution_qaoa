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


# Final "readout kick": makes the last CZ colour pass non-diagonal before measurement.
FINAL_KICK = 0.08


def cost_edge(layer, theta, edge):
    # theta = [m1, m2, m3, zz1, d1, yy1, d2, d3, tzz, td1, td2, td3, tm1, tm2, tm3]
    k = layer["index"]
    w = edge["w"]
    t = 1.0 if edge["triangles"] > 0 else 0.0
    if k == 0:
        # Front-loaded Cartan layer (pure ZZ: the tiny YY angle is traded for FINAL_KICK's T-cost)
        d = theta[4] + t * theta[9]
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1),
                ("rz", 1, (theta[3] + t * theta[8]) * w),
                ("cx", 0, 1), ("s", 0), ("s", 1), ("rx", 0, d), ("rx", 1, d)]
    # Clifford tail: exp(+i pi/4 sign(w) ZZ) = CZ.(Sdg x Sdg), ONE cx, interleaved kicks.
    d = theta[6 + k - 1] + t * theta[10 + k - 1]
    ph = "sdg" if w >= 0 else "s"
    if k == 2:
        # kick-FIRST in the final layer, so the last colour pass is followed by FINAL_KICK
        return [("rx", 0, d), ("rx", 1, d), ("cz", 0, 1), (ph, 0), (ph, 1)]
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    t = 1.0 if node["triangles"] > 0 else 0.0
    k = layer["index"]
    if k == 2:
        m = FINAL_KICK
    else:
        m = theta[k] + t * theta[12 + k]
        if k == 1:
            # the first kick of the (kick-first) final layer is pulled out of the layer-1 mixer
            m -= theta[7]
    if abs(m) < 1e-12:
        return []
    return [("rx", 0, m)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235]),
}


# Cartan-packed p=3 schedule: gamma2 = pi/4 and beta2 = pi/8 snapped to single-T angles to pay
# (in T-count) for the YY pair-flip angles delta2, delta3 (delta1 = 0: plain RZZ in layer 1).
# The free angles are nudged (<0.008 rad, AR cost < 1e-5) to values with low gridsynth T-count.
PACKED3 = ([0.4562, math.pi / 4, 1.0491], [0.5428, math.pi / 8, 0.2033], [0.0, 0.1096, 0.0])


# Front-loaded Cartan + double Clifford tail (optimised once in ideal simulation on small
# 3-regular graphs; m1 snapped to 0). No oracle calls.
# Angles snapped to low-T gridsynth islands: zz1, d1, d3 (22 T each), yy1 (22 T), d2 (22 T),
# d2 + m2 (22 T, the last kick of layer 2 merges with the mixer), and m3 = -d3 so that the last
# kick of layer 3 cancels against the final mixer (free), as in the Clifford-tail family.
FRONT = [0.0, 0.295 - 0.5025, -0.2537, -0.628, 0.5024, 0.033, 0.5025, 0.2537,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def schedule(info, oracle):
    return list(FRONT)
# EVOLVE-BLOCK-END
