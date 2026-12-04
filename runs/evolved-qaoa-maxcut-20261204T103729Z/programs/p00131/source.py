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


def _pair(zz, yy, w):
    # exp(-i zz w ZZ/2) * exp(-i yy w YY/2) on ONE cx pair:
    # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); the S frame turns XX into YY.
    if yy == 0.0:
        return [("rzz", 0, 1, zz * w)]
    return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, yy * w), ("rz", 1, zz * w),
            ("cx", 0, 1), ("s", 0), ("s", 1)]


def cost_edge(layer, theta, edge):
    k = layer["index"]
    w = edge["w"]
    if k < 2:
        zz, yy, d = theta[3 + 3 * k], theta[4 + 3 * k], theta[5 + 3 * k]
        if k == 0 and edge.get("triangles", 0):
            zz += theta[13]
        gates = _pair(zz, yy, w)
        if d != 0.0:
            gates += [("rx", 0, d), ("rx", 1, d)]
        return gates
    # Final layer: gamma = pi/2 exactly, exp(+i (pi/4) ZZ) == CZ . (Sdg x Sdg): ONE cx, zero T.
    # The interleaved rx kick (neighbour-conditioned bit flip) is emitted only on triangle-free
    # edges: on a triangle edge the layer is pure Clifford (no synthesised rotation at all).
    d = theta[9] * (theta[14] if edge.get("triangles", 0) else 1.0)
    ph = "sdg" if w >= 0 else "s"
    gates = [("cz", 0, 1), (ph, 0), (ph, 1)]
    if d != 0.0:
        gates += [("rx", 0, d), ("rx", 1, d)]
    return gates


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    beta = theta[k]
    if node.get("triangles", 0):
        beta += theta[10 + k]
    return [("rx", 0, beta)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# theta layout: M (per-layer node rx), (ZZ, YY, D) for layers 1 and 2 (ZZ and YY share one cx pair,
# D = interleaved per-edge rx kick), D3 = kick of the CZ layer, triangle-conditioned offsets.
# All non-Clifford angles sit on low-T gridsynth islands (eps = 1e-3); YY2 = pi/4 is Clifford+T-cheap.
M = [1.07486, -1.95548, 0.26235]
ZZ1, YY1, D1 = 0.5025, 0.0, -0.26304
ZZ2, YY2, D2 = -0.25382, math.pi / 4, 0.0
D3 = 0.0895
M_TRI = [-0.1837, -0.0717, 0.1505]
ZZ1_TRI = -0.118
D3_TRI = 0.0   # relative kick strength on triangle edges in the CZ layer (0 = Clifford-only)


def schedule(info, oracle):
    return list(M) + [ZZ1, YY1, D1, ZZ2, YY2, D2, D3] + list(M_TRI) + [ZZ1_TRI, D3_TRI]
# EVOLVE-BLOCK-END
