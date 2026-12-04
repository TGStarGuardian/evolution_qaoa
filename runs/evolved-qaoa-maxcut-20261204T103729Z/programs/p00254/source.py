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
    p = layer["p"]
    w = edge["w"]
    gamma = theta[k]
    kappa = theta[2 * p + k] if len(theta) > 2 * p + k else 0.0
    kick = theta[3 * p + k] if len(theta) > 3 * p + k else 0.0
    if k == p - 1 and kappa == 0.0 and abs(abs(w) - 1.0) < 1e-12 and abs(gamma - math.pi / 2) < 1e-12:
        # Clifford closing: exp(+i (pi/4) w ZZ) = CZ.(Sdg x Sdg) (w = +1) or CZ.(S x S) (w = -1),
        # one cx and no T; the last mixer is Trotterised into X kicks after every colour class.
        ph = "sdg" if w > 0 else "s"
        out = [("cz", 0, 1), (ph, 0), (ph, 1)]
    elif kappa == 0.0:
        # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
        out = [("rzz", 0, 1, -gamma * w)]
    else:
        # exp(+i gamma w ZZ/2) * exp(-i kappa w YY/2): same 2 cx as RZZ.
        # cx (rx_c(kappa) x rz_t(-gamma)) cx = exp(-i kappa XX/2) exp(+i gamma ZZ/2);
        # conjugating with S on both qubits maps XX -> YY and leaves ZZ unchanged.
        out = [("sdg", 0), ("sdg", 1),
               ("cx", 0, 1),
               ("rx", 0, kappa * w), ("rz", 1, -gamma * w),
               ("cx", 0, 1),
               ("s", 0), ("s", 1)]
    if kick != 0.0:
        # colour-interleaved mixer: X kick on both endpoints after the edge gate
        out += [("rx", 0, kick), ("rx", 1, kick)]
    return out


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

# p = 3 with a YY pair-flip term in the middle layer (kappa_2), whose extra T cost is paid by
# snapping gamma_2 = pi/4 and beta_2 = pi/8 onto the Clifford+T grid (1 T per rotation).
# Free angles re-optimised by exact simulation on random n = 12 cubic graphs.
# T-island co-design: YY terms in layers 2 and 3; every free angle sits on a low-T gridsynth
# island (22-28 T instead of ~32) inside the flat region of the AR landscape, which funds kappa_3.
# Clifford-closed variant: layer 3 is a 1-cx CZ pass (gamma = pi/2) with interleaved X kicks;
# layer 2 keeps the YY pair-flip term and also gets interleaved kicks. Order:
# (gammas), (betas), (kappas), (kicks). Exact-simulation optimum on random n = 12 cubic graphs.
YY3 = ([0.5012, math.pi / 4, math.pi / 2],
       [0.5665, math.pi / 8, 0.0],
       [0.0, 0.1746, 0.0],
       [0.0, 0.0, 0.2695])


def schedule(info, oracle):
    p = info["p"]
    if p == 3:
        g, b, k, q = YY3
        return list(g) + list(b) + list(k) + list(q)
    gammas, betas = FIXED[p]
    return list(gammas) + list(betas) + [0.0] * p
# EVOLVE-BLOCK-END
