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
# Lattice-core QAOA with interleaved outer mixers (constants tied to the Clifford+T lattice and
# to low-T gridsynth islands, so they live here and theta from schedule() is not used).
#   layer 1: rzz(-G1) per edge, each followed by rx(D1) on both endpoints; node mixer rx(2*B1)
#   layer 2: gamma = pi/4 (rzz = 1 T), beta = pi/8 (rx(pi/4) = 1 T): exactly synthesisable core
#   layer 3: rzz(-G3) per edge, each followed by rx(D3) on both endpoints; node mixer rx(2*B3)
# Compiled rz angles and their eps = 1e-3 T cost: -G1 (24), -G3 (22), pi + D1 (28), pi + D3 (28),
# pi + 2*B1 + D1 = pi + 1.0062 (28), pi + 2*B3 + D3 = pi + 0.4061 (28).
_G = (0.4571, math.pi / 4, 1.0681)
_D = (0.0903, 0.0, 0.1151)
_B = ((1.0062 - 0.0903) / 2.0, math.pi / 8, (0.4061 - 0.1151) / 2.0)


def structure(info):
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"] % 3
    gates = [("rzz", 0, 1, -_G[k] * edge["w"])]
    d = _D[k]
    if d != 0.0:
        # mixer slice interleaved between the edge-colour classes (no extra cx)
        gates += [("rx", 0, d), ("rx", 1, d)]
    return gates


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"] % 3
    return [("rx", 0, 2.0 * _B[k])]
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


def schedule(info, oracle):
    gammas, betas = FIXED[info["p"]]
    return list(gammas) + list(betas)
# EVOLVE-BLOCK-END
