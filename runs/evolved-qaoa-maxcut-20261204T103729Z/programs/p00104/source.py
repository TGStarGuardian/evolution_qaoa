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
    # 3 QAOA-type layers (8 + 8 + 4 cx layers) + one Clifford CZ local-search sweep (4 cx layers)
    return {"p": 4}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    w = edge["w"]
    if k == 0:
        # RZZ cost layer with endpoint X kicks interleaved between colour classes
        d = theta[4]
        return [("rzz", 0, 1, theta[3] * w), ("rx", 0, d), ("rx", 1, d)]
    if k == 1:
        # ZZ + YY in one cx pair: cx (rx_c(a) x rz_t(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2), S frame -> YY
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[6]), ("rz", 1, theta[5] * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    # k = 2, 3: Clifford phase exp(+i pi/4 ZZ) = CZ.(Sdg x Sdg) (ONE cx, no rotation), followed by
    # endpoint kicks; commuted through later CZs they become neighbour-conditioned bit flips.
    ph = "sdg" if w >= 0 else "s"
    d = theta[7] if k == 2 else theta[8]
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    if k >= 3:
        return []   # tail sweep: the interleaved kicks are the only mixing
    return [("rx", 0, theta[k])]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Fixed, instance-independent angles for 3-regular graphs (Wurtz & Lykov, PRA 104, 052419 (2021)).
# Gridsynth-island angles: each angle is moved (by < 0.035 rad, inside the flat AR basin of the
# Wurtz-Lykov angles) to the centre of a nearby interval where the eps = 1e-3 Clifford+T
# synthesis of the compiled rz is short. Compiled rz angles: -gamma (rzz) and pi + 2*beta (rx).
# T per rotation: gammas 28, 28, 22 (was 30, 32, 34); betas 22, 22, 22 (was 34, 36, 30).
# p = 3: angles re-optimised jointly with the final-layer YY angle (last entry) on random
# n = 12 3-regular graphs (statevector, triangle damping included).
# theta = [node-mixer rx angles of layers 1-3, ZZ1, kick1, ZZ2, YY2, kick3, kick4]
# Re-optimised by exact statevector simulation on random n = 12 cubic graphs (4-layer structure).
CZ2 = [0.9742, -1.9369, 0.2936, 0.5045, -0.2573, -0.2314, math.pi / 4, 0.1236, 0.0895]


def schedule(info, oracle):
    return list(CZ2)
# EVOLVE-BLOCK-END
