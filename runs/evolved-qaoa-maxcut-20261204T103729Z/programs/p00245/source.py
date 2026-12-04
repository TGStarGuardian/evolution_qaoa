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
    # triangle edges: shorter loops, damp the phase (local, label-free rule)
    t = edge.get("triangles", 0)
    if t:
        gamma = gamma * (1.0 - 0.08 * min(t, 2))
    w = edge["w"]
    k = layer["index"]
    if k == layer["p"] - 1 and len(theta) > 2 * layer["p"]:
        # Final layer: ZZ phase and a YY rotation sharing ONE cx pair.
        # cx (rx(a) x rz(b)) cx = exp(-i a XX/2) exp(-i b ZZ/2); the S frame turns XX into YY.
        a = theta[2 * layer["p"]] * w
        return [("sdg", 0), ("sdg", 1), ("cx", 0, 1), ("rx", 0, a), ("rz", 1, -gamma * w),
                ("cx", 0, 1), ("s", 0), ("s", 1)]
    # exp(-i gamma w (1 - ZZ)/2)  ==  RZZ(-gamma * w) up to global phase
    return [("rzz", 0, 1, -gamma * w)]


def mixer_edge(layer, theta, edge):
    return []


def mixer_node(layer, theta, node):
    beta = theta[layer["p"] + layer["index"]]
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


# Island ladder along the collective mode gamma -> gamma (1 + t), beta -> beta (1 - t).
# Every rung is pre-snapped to low-T gridsynth islands (T per rotation in comments).
LADDER = (
    (-0.130, [0.35189, 0.70227, 0.81219], [0.66670, 0.49753, 0.25770], True),   # 22 28 22 | 28 28 28
    (-0.065, [0.38430, 0.75903, 0.87637], [0.63165, 0.46679, 0.24287], True),   # 22 22 22 | 28 22 28
    (0.0, [0.4062, 0.8118, 0.93355], [0.5931, 0.4383, 0.22805], True),          # 28 28 22 | 22 22 22
    (0.065, [0.42810, 0.86857, 0.99523], [0.55680, 0.40606, 0.21373], False),   # 30 28 28 | 24 22 30
    (0.130, [0.45701, 0.91483, 1.05491], [0.51575, 0.37957, 0.20265], False),   # 24 28 28 | 30 22 28
)
PROBE_H = 0.12      # probe points t = +-PROBE_H
CURVATURE = 1.8     # prior |d2 f / dt2| of oracle value (E[cut]/sum|w|) along the mode


def schedule(info, oracle):
    gammas, betas, a_yy = FIXED[info["p"]]
    base = list(gammas) + list(betas) + [a_yy]
    if info["p"] != 3 or info.get("oracle_budget", 0) < 2 or oracle is None:
        return base
    try:
        fp = float(oracle([g * (1.0 + PROBE_H) for g in gammas]
                          + [b * (1.0 - PROBE_H) for b in betas] + [a_yy]))
        fm = float(oracle([g * (1.0 - PROBE_H) for g in gammas]
                          + [b * (1.0 + PROBE_H) for b in betas] + [a_yy]))
    except Exception:
        return base
    if not (math.isfinite(fp) and math.isfinite(fm)):
        return base
    # one Newton step with prior curvature, then round to the nearest island rung
    t = (fp - fm) / (2.0 * PROBE_H) / CURVATURE
    rung = min(LADDER, key=lambda r: abs(r[0] - t))
    theta = list(rung[1]) + list(rung[2])
    if rung[3]:
        theta.append(a_yy)
    return theta
# EVOLVE-BLOCK-END
