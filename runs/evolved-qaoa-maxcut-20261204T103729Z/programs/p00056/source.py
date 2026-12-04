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
    # Three passes over the edges, each with its own job (cx per edge: 2 + 2 + 1 = 5, not 6):
    #   pass 0  "phase + interleaved mixing": RZZ, then a small RX on both endpoints inside the
    #           edge template, so every qubit is mixed a little between its edge gates
    #   pass 1  "XYZ edge gate": ZZ and YY rotations of one edge share a single cx pair
    #   pass 2  "Clifford phase": gamma = pi/2, one cx per edge, again with interleaved mixing
    return {"p": 3}


def cost_edge(layer, theta, edge):
    k = layer["index"]
    w = edge["w"]
    if k == 0:
        d = theta[4]
        return [("rzz", 0, 1, theta[3] * w), ("rx", 0, d), ("rx", 1, d)]
    if k == 1:
        # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); S (.) Sdg turns XX into YY.
        # a = pi/4 costs a single T gate.
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, theta[6]), ("rz", 1, theta[5] * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    # exp(+i pi/4 ZZ) = (Sdg x Sdg) CZ: a Clifford phase separator (gamma = pi/2) with ONE cx
    d = theta[7]
    ph = "sdg" if w >= 0 else "s"
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, d), ("rx", 1, d)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    return [("rx", 0, theta[layer["index"]])]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
# Instance-independent angles for 3-regular graphs, tuned once on random n = 12 graphs (the
# optimum is flat and the same on disjoint graph sets).
# theta = [m0, m1, m2, zz1, d1, zz2, a2, d3]
#   m_k : RX angle of the node mixer after pass k
#   zz1 : RZZ angle of pass 0;  d1: RX angle of the interleaved mixing in pass 0
#   zz2 : ZZ angle of pass 1;   a2: YY angle of pass 1 (pi/4: one T gate per edge)
#   d3  : RX angle of the interleaved mixing in the Clifford pass 2
# Every non-Clifford angle sits at the centre of a gridsynth island (eps = 1e-3) of its compiled
# rz angle (zz, pi - d1, m0 + d1, m1, m2 + d3, ...): 22 T per rotation, 28 T for d3.
M = [1.07486, -1.95548, 0.26235]
ZZ1, D1 = 0.5025, -0.26304
ZZ2, A2 = -0.25382, math.pi / 4
D3 = 0.0895


def schedule(info, oracle):
    return list(M) + [ZZ1, D1, ZZ2, A2, D3]
# EVOLVE-BLOCK-END
