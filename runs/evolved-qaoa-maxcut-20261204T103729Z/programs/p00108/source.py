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
    if k == 0:
        d = theta[4]
        # frustrated (triangle) edges get their own, weaker, first-layer phase
        zz = theta[3] + (theta[11] if edge.get("triangles", 0) and len(theta) > 11 else 0.0)
        return [("rzz", 0, 1, zz * w), ("rx", 0, d), ("rx", 1, d)]
    if k == 1:
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[6]), ("rz", 1, theta[5] * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    d = theta[7]
    ph = "sdg" if w >= 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    beta = theta[k]
    # nodes on a triangle (smallest frustrated cycle) use their own mixer angle in every layer
    if node.get("triangles", 0) and len(theta) > 8 + k:
        beta += theta[8 + k]
    return [("rx", 0, beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
# Gridsynth-island angles: each angle is moved (by < 0.035 rad, inside the flat AR basin of the
# Wurtz-Lykov angles) to the centre of a nearby interval where the eps = 1e-3 Clifford+T
# synthesis of the compiled rz is short. Compiled rz angles: -gamma (rzz) and pi + 2*beta (rx).
# T per rotation: gammas 28, 28, 22 (was 30, 32, 34); betas 22, 22, 22 (was 34, 36, 30).
# Mixed-layer parametrisation: M = per-node rx angles, then (ZZ1, D1), (ZZ2, A2 = pi/4 Clifford+T-cheap),
# D3 = per-edge X kick of the CZ layer.
M = [1.07486, -1.95548, 0.26235]
ZZ1, D1 = 0.5025, -0.26304
ZZ2, A2 = -0.25382, math.pi / 4
D3 = 0.0895
# Triangle-conditioned offsets (local, label-free rule): mixer-angle offsets for nodes that lie on a
# triangle (one per layer) and the first-layer ZZ offset for triangle edges. Optimised by exact
# simulation on random n = 12 cubic graphs with triangles, then moved onto low-T gridsynth islands.
M_TRI = [-0.1837, -0.0717, 0.1505]
ZZ1_TRI = -0.118


def schedule(info, oracle):
    return list(M) + [ZZ1, D1, ZZ2, A2, D3] + list(M_TRI) + [ZZ1_TRI]
# EVOLVE-BLOCK-END
