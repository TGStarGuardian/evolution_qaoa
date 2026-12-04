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
# Kicked graph-state QAOA with a kick-free Clifford closing layer (p = 4, cx depth ~20).
# Angles live here (the schedule's theta is not used): all rotation angles sit on low-T islands.
ZZ1 = -0.6376                      # layer-1 tunable RZZ angle
KICK = (0.5025, 0.5613, 0.2634, 0.0)   # per-edge RX kicks; layer 4 has none
MIX = (0.0, -0.2979, -0.2634, -0.1775)  # d2+m2 = 0.2634 (island); m3 = -d3 cancels; m4 island


def structure(info):
    return {"p": 4}


def cost_edge(layer, theta, edge):
    # Layer 1: tunable RZZ (2 cx).  Layers 2-4: Clifford separator exp(+i pi/4 w ZZ) = CZ.(Sdg x Sdg)
    # (1 cx).  Layers 1-3 interleave an RX kick on both endpoints after every edge gate; layer 4 is a
    # bare graph-state (stabiliser) round followed only by the uniform read-out rotation MIX[3].
    k = layer["index"]
    w = edge["w"]
    d = KICK[k] if k < len(KICK) else 0.0
    if k == 0:
        return [("rzz", 0, 1, ZZ1 * w), ("rx", 0, d), ("rx", 1, d)]
    ph = "sdg" if w >= 0 else "s"
    gates = [("cz", 0, 1), (ph, 0), (ph, 1)]
    if abs(d) > 1e-12:
        gates += [("rx", 0, d), ("rx", 1, d)]
    return gates


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    k = layer["index"]
    m = MIX[k] if k < len(MIX) else 0.0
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
PACKED3 = ([0.4562, math.pi / 4, 1.0491], [0.5428, math.pi / 8, 0.2033], [0.0, 0.1096, 0.0573])


# Kicked graph-state schedule [m1, m2, m3, zz1, d1, d2, d3], optimised on n=12 cubic graphs and
# snapped to low-T gridsynth islands; m3 = -d3 cancels the last kick of layer 3 on every vertex.
KICKED = [0.0, -0.1767, -0.2634, -0.6376, 0.5025, 0.5613, 0.2634]


def schedule(info, oracle):
    return list(KICKED)
# EVOLVE-BLOCK-END
