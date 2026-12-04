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
    k = layer["index"]
    p = layer["p"]
    # triangle edges: shorter loops, damp the phase (local, label-free rule); the Clifford+T
    # middle layer (gamma = pi/4 exactly) is NOT damped so its compiled rz stays a single T.
    t = edge.get("triangles", 0)
    if t and not (p == 3 and k == 1):
        gamma = gamma * (1.0 - 0.08 * min(t, 2))
    w = edge["w"]
    kidx = 2 * p + k - 1  # YY pair-flip angle of layer k (layers 2..p), theta = g, b, kappas
    if k >= 1 and len(theta) > kidx and theta[kidx] != 0.0:
        # ZZ phase and a YY pair-flip rotation sharing ONE cx pair.
        # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); the S frame turns XX into YY.
        a = theta[kidx] * w
        if _framed(theta, p):
            # global S-frame (opened once per qubit after mixer 1, see mixer_node): no per-edge
            # S/Sdg, so nothing spoils the merging of single-qubit gates (T-count stays low)
            return [("cx", 0, 1), ("rx", 0, a), ("rz", 1, -gamma * w), ("cx", 0, 1)]
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, a), ("rz", 1, -gamma * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
    return [("rzz", 0, 1, -gamma * w)]


def mixer_edge(layer, theta, edge):
    return []


def _framed(theta, p):
    return p == 3 and len(theta) == 8


def mixer_node(layer, theta, node):
    p, k = layer["p"], layer["index"]
    beta = theta[p + k]
    if _framed(theta, p):
        # Layers 2-3 run in the frame S^dag (.) S: XX -> YY on edges, while the X mixer becomes
        # S^dag rx(2b) S = ry(-2b). The frame is opened once (Sdg after mixer 1) and its closing
        # S is diagonal, i.e. irrelevant before the Z-basis measurement, so it is omitted.
        if k == 0:
            return [("rx", 0, 2.0 * beta), ("sdg", 0)]
        return [("ry", 0, -2.0 * beta)]
    return [("rx", 0, 2.0 * beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
# Gridsynth-island angles: each angle is moved (by < 0.035 rad, inside the flat AR basin of the
# Wurtz-Lykov angles) to the centre of a nearby interval where the eps = 1e-3 Clifford+T
# synthesis of the compiled rz is short. Compiled rz angles: -gamma (rzz) and pi + 2*beta (rx).
# T per rotation: gammas 28, 28, 22 (was 30, 32, 34); betas 22, 22, 22 (was 34, 36, 30).
# p = 3: angles re-optimised jointly with the final-layer YY angle (last entry) on random
# n = 12 3-regular graphs (statevector, triangle damping included).
FIXED = {
    1: ([0.616], [0.393], 0.0),
    2: ([0.488, 0.898], [0.555, 0.293], 0.0),
    3: ([0.4062, 0.8118, 0.93355], [0.5931, 0.4383, 0.22805], 0.07935),
}


# p = 3 "T-funded pair-flip" schedule: gamma_2 = pi/4 (1 T per edge, undamped) pays for a YY
# pair-flip term kappa_2 in the middle layer; kappa_3 kept in the last layer. Joint exact
# statevector optimum on random n = 12 cubic graphs (ideal AR 0.9206 vs 0.9106 for the parent),
# then each angle moved (<= 0.0065 rad) to a low-T gridsynth island of its compiled rz:
# rz(-g1) 24 T, rz(-g3) 28, rz(2b1-pi) 22, rz(pi-2b2) 22, rz(pi-2b3) 28, rz(pi+k2) 22, rz(pi+k3) 28.
# theta = [g1, g2, g3, b1, b2, b3, kappa_2, kappa_3]
PAIRFLIP3 = [0.45723, math.pi / 4, 0.97934, 0.5932, 0.43849, 0.20558, 0.17748, 0.11466]


def schedule(info, oracle):
    if info["p"] == 3:
        return list(PAIRFLIP3)
    gammas, betas, a_yy = FIXED[info["p"]]
    return list(gammas) + list(betas) + [0.0] * (info["p"] - 2) + [a_yy]
# EVOLVE-BLOCK-END
