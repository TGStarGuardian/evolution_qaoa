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


Q = math.pi / 4
WORDS = ((1, 3), (3, 2))
G_EFF = (0.5480284, math.pi / 3, math.pi / 2)
ANG = (0.5025, 2.3825, 1.8245, 0.3850, 1.3740, 0.9230, 0.2630)
READOUT = -0.10


def cost_edge(layer, theta, edge):
    theta = ANG
    k = min(layer["index"], 2)
    w = edge["w"]
    if abs(abs(w) - 1.0) > 1e-9:
        a = theta[6] if k == 2 else theta[3 * k]
        return [("rzz", 0, 1, -G_EFF[k] * w), ("rx", 0, a), ("rx", 1, a)]
    if k < 2:
        kick, post, pre = theta[3 * k], theta[3 * k + 1], theta[3 * k + 2]
        a, b = WORDS[k]
        s = 1.0 if w > 0 else -1.0
        t, c = (1, 0) if k == 0 else (0, 1)
        return [("rx", t, pre), ("cx", c, t),
                ("rz", t, s * a * Q), ("rx", t, b * Q), ("rz", t, s * a * Q),
                ("cx", c, t), ("rx", t, post), ("rx", c, kick)]
    kick = theta[6]
    if w > 0:
        return [("cz", 0, 1), ("sdg", 0), ("sdg", 1), ("rx", 0, kick), ("rx", 1, kick)]
    return [("cz", 0, 1), ("s", 0), ("s", 1), ("rx", 0, kick), ("rx", 1, kick)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    if layer["index"] == layer["p"] - 1 and READOUT != 0.0:
        # readout-edge counter-rotation: partly un-does each qubit's last unconditioned kick
        return [("rx", 0, READOUT)]
    return []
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
# Island-funded version: YY term in layers 2 AND 3. Every free angle sits at the centre of a
# low-T "island" of the eps = 1e-3 gridsynth cost of its compiled rz (islands are ~1e-3 rad wide,
# the AR landscape is flat on ~1e-2 rad), which pays for the 18 extra kappa_3 rotations:
#   rz(-gamma):      gamma_1 = 0.4565 (24 T), gamma_3 = 1.0555 (28 T)
#   rz(kappa - pi):  kappa_2 -> rz(-2.94465) (22 T), kappa_3 -> rz(-3.0520) (28 T)
#   rz(pi - 2 beta): beta_1 -> rz(2.0272) (24 T), beta_3 -> rz(2.75695) (22 T)
YY3 = ([0.4565, math.pi / 4, 1.0555],
       [(math.pi - 2.0272) / 2.0, math.pi / 8, (math.pi - 2.75695) / 2.0],
       [0.0, math.pi - 2.94465, math.pi - 3.0520])


# Two QAOA layers + one Clifford "local-search" layer (theta = gammas, betas, kappas, alphas):
#   layer 1: plain cost layer gamma_1 + X mixer beta_1
#   layer 2: gamma_2 = pi/4, beta_2 = pi/8 (1 T per rotation) + YY pair-flip term kappa_2
#   layer 3: gamma_3 = pi/2 done as CZ (ONE cx per edge, no rotation) with interleaved mixer alpha_3
# 90 cx instead of 108 (cx depth 20 instead of 24) and 84 synthesised rotations instead of 96.
# Angles: exact-simulation optimum on 14 random n = 12 cubic graphs, then moved (<= 0.025 rad,
# ideal AR -0.0006) to the centres of low-T islands of the eps = 1e-3 gridsynth cost:
#   rz(-gamma_1) = rz(-0.5025) (22 T);  rz(2 beta_1 - pi) = rz(-2.02725) (24 T)
#   rz(pi + kappa_2) = rz(3.318875) (22 T)
#   rz(2 alpha_3 - pi) = rz(-2.8785), rz(pi/2 -+ 2 alpha_3) (22 T each)
CZLS = ([0.5025, math.pi / 4, math.pi / 2],
        [(math.pi - 2.02725) / 2.0, math.pi / 8, 0.0],
        [0.0, 3.318875 - math.pi, 0.0],
        [0.0, 0.0, (math.pi - 2.8785) / 2.0])


# "Seed-and-sweep" schedule: ONE YY-rotation layer with interleaved kicks, then TWO Clifford CZ
# sweeps (1 cx per edge each) with interleaved kicks: 4 cx per edge in total (72 cx at n = 12,
# cx depth 16) instead of 6 (108). theta = [YY, D1, M1, D2, M2, D3, M3]; M1 = pi/2 is Clifford.
# Angles from exact-simulation optimisation on random n = 12 cubic graphs.
# Measurement-edge pruning: M3 = -D3 exactly, so the kick after each qubit's LAST CZ (which would
# act right before readout) cancels and that run compiles to a bare Sdg (0 T, 0 sx): 12 fewer
# synthesised rotations. D1, D2, M2, D3 stay on their low-T gridsynth islands (off-island: ~31 T each).
_D3 = 0.25383
# Seed angle off the T lattice: 3*pi/4 over-rotates (ideal AR peaks broadly at 2.51..2.54 rad,
# +0.012). 2.5135 is the centre of a 22-T island of the compiled rz(a + pi); the 18 seed rotations
# use up the T budget the Clifford sweeps left free (T ratio ~0.98), cx count/depth unchanged.
_SEED = 2.5135
SWEEP = [_SEED, -2.57708, math.pi / 2, 0.56449, -0.21261, _D3, -_D3]


# Seed + ONE Clifford sweep (p = 2): theta = [YY, D1, M1, D2, M2] with M2 = -D2 (readout pruning).
_D2S = 0.4695
SWEEP2 = [2.4409, -2.6461, 1.6292, _D2S, -_D2S]


def schedule(info, oracle):
    return [0.3850, 1.3740, 0.9230, 0.5025, 3 * math.pi / 4, 1.8245, 0.2630]
# EVOLVE-BLOCK-END
