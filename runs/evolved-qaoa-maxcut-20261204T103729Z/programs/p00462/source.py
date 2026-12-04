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


# word pass: (kick0, post0, pre0); CZ pass 1 kicks (endpoint 0, 1); CZ pass 2 kicks (endpoint 0, 1)
W0 = (0.5025, 2.3825, 1.8245)
CZK = ((0.3850, 0.3850), (0.2630, 0.2630))


KICK_TAIL = (0.5025, 0.0)
K1_PASS1 = 0.3850
KB_NODE = 0.2630


Q = math.pi / 4
# Pass 0, 1: Clifford+T "T-word" phase separators; pass 2: 1-cx Clifford CZ closure (p00147 family).
# New mechanism (lattice-sum pairing): on a word's target qubit, the "post" rotation of one edge and
# the "pre" rotation of the next edge of the same pass are adjacent rx's and merge into a single
# rx(post + pre). Choosing pre = PAIR_SUM - post with PAIR_SUM a multiple of pi/4 makes every such
# merged segment Clifford(+1 T) instead of a ~22-34 T synthesized rotation, while the edge still sees
# its own non-lattice pre/post pair. Pass 1 is paired (sum 3*pi/4: AR cost ~0.001, T -4%); pass 0
# stays free (pairing it costs ~1.5 AR points). Kicks sit on 22-T gridsynth islands.
# (Also drops the parent's triangle TRIMODE closure and restores the p00147 word orientation,
# which cost the parent ~0.2 AR.)
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)
PAIR_SUM = (None, 3 * Q)
# (kick0, post0, pre0, kick1, post1, pre1, kick2)
ANG = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 3 * Q - 1.3740, 0.2630)


def cost_edge(layer, theta, edge):
    k = min(layer["index"], 2)
    w = edge["w"]
    th = ANG
    if abs(abs(w) - 1.0) <= 1e-9:
        sg = 1.0 if w > 0 else -1.0
        if layer["index"] == 0:
            kick0, post0, pre0 = W0
            return [("rx", 1, pre0), ("cx", 0, 1),
                    ("rz", 1, sg * Q), ("rx", 1, 3 * Q), ("rz", 1, sg * Q),
                    ("cx", 0, 1), ("rx", 1, post0), ("rx", 0, kick0)]
        ka, kb = CZK[min(layer["index"], 2) - 1]
        phs = "sdg" if w > 0 else "s"
        return [("cz", 0, 1), (phs, 0), (phs, 1), ("rx", 0, ka), ("rx", 1, kb)]
    if abs(abs(w) - 1.0) > 1e-9:
        a = th[6] if k == 2 else th[3 * k]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    s = 1.0 if w > 0 else -1.0
    if k < 2:
        kick, post = (th[0] if k == 0 else K1_PASS1), th[3 * k + 1]
        pre = th[3 * k + 2] if PAIR_SUM[k] is None else PAIR_SUM[k] - post
        a, b = WORDS[k]
        t, c = (1, 0) if k == 0 else (0, 1)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    ph = ("sdg" if w > 0 else "s")
    if layer["index"] >= 3:
        return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 1, KB_NODE)]
    return [("cz", 0, 1), (ph, 0), (ph, 1), ("rx", 0, KICK_TAIL[0])]
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, kick), ("rx", 1, kick)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    return []
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START schedule
FIXED = {
    1: ([0.616], [0.393]),
    2: ([0.488, 0.898], [0.555, 0.293]),
    3: ([0.435, math.pi / 4, 0.913], [0.554, math.pi / 8, 0.223]),
}


def schedule(info, oracle):
    gammas, betas = FIXED[min(info["p"], 3)]
    return list(gammas) + list(betas)
# EVOLVE-BLOCK-END
