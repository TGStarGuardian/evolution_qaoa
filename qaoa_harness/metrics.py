"""Gate IR -> Qiskit circuit, compilation to {cx, rz, sx, x}, and cost metrics.

Cost metrics (design Q7/Q16):
  - all-to-all connectivity, Qiskit transpile optimization_level=1 to {cx, rz, sx, x}
  - cx_count, cx_depth (depth counting only cx gates), depth (all gates)
  - T-count: every rz is synthesised to Clifford+T. Angles that are multiples of pi/2 are
    Clifford (cost 0); odd multiples of pi/4 cost 1 T; anything else costs the exact
    gridsynth T-count at epsilon = 1e-3 (cached per angle).
  - rot_depth: depth counting only non-Clifford rotations (proxy for T-depth / ~T per rotation)
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from qiskit import QuantumCircuit, transpile

BASIS = ["cx", "rz", "sx", "x"]
EPS = 1e-3
ONEQ = {"h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz"}
TWOQ = {"cx", "cz", "swap", "rzz", "rxx", "ryy", "rzx", "iswap"}
PARAM = {"rx", "ry", "rz", "rzz", "rxx", "ryy", "rzx"}


class GateError(ValueError):
    pass


def check_gate(g, arity: int):
    if not isinstance(g, (tuple, list)) or len(g) < 2:
        raise GateError(f"malformed gate {g!r}")
    name = g[0]
    if name in ONEQ:
        nq = 1
    elif name in TWOQ:
        nq = 2
    else:
        raise GateError(f"unknown gate name {name!r}")
    if nq > arity:
        raise GateError(f"gate {name} needs {nq} qubits but only {arity} available here")
    qs = list(g[1:1 + nq])
    if len(qs) != nq or any((not isinstance(q, (int, np.integer))) or q < 0 or q >= arity for q in qs):
        raise GateError(f"bad qubit indices in {g!r}")
    if nq == 2 and qs[0] == qs[1]:
        raise GateError(f"repeated qubit in {g!r}")
    if name in PARAM:
        if len(g) != 2 + nq:
            raise GateError(f"gate {name} needs one angle: {g!r}")
        th = float(g[1 + nq])
        if not math.isfinite(th):
            raise GateError(f"non-finite angle in {g!r}")
        return name, [int(q) for q in qs], th
    if len(g) != 1 + nq:
        raise GateError(f"gate {name} takes no angle: {g!r}")
    return name, [int(q) for q in qs], None


def append(qc: QuantumCircuit, name, qs, th):
    getattr(qc, name)(*( [th] if th is not None else []), *qs)


def compile_circuit(qc: QuantumCircuit) -> QuantumCircuit:
    return transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=7)


def _norm_angle(th: float) -> float:
    return math.remainder(th, 4 * math.pi)


def clifford_class(th: float):
    """0 = Clifford, 1 = single T, None = needs synthesis."""
    k = th / (math.pi / 4)
    kr = round(k)
    if abs(k - kr) < 1e-9:
        return 0 if kr % 2 == 0 else 1
    return None


@lru_cache(maxsize=100000)
def _gridsynth_t(th_key: float) -> int:
    import mpmath
    from pygridsynth.gridsynth import gridsynth_gates
    mpmath.mp.dps = 30
    s = gridsynth_gates(theta=mpmath.mpf(th_key), epsilon=mpmath.mpf(EPS))
    return s.count("T")


def t_cost(th: float) -> int:
    th = _norm_angle(th)
    c = clifford_class(th)
    if c is not None:
        return c
    return _gridsynth_t(round(th, 12))


def metrics(tqc: QuantumCircuit) -> dict:
    n = tqc.num_qubits
    ops = tqc.count_ops()
    cx_count = int(ops.get("cx", 0))
    # cx depth and non-Clifford rotation depth via per-qubit layer tracking
    cx_layer = [0] * n
    rot_layer = [0] * n
    tcount = 0
    nonclifford = 0
    for inst in tqc.data:
        name = inst.operation.name
        qs = [tqc.find_bit(q).index for q in inst.qubits]
        if name == "cx":
            d = max(cx_layer[q] for q in qs) + 1
            for q in qs:
                cx_layer[q] = d
            r = max(rot_layer[q] for q in qs)
            for q in qs:
                rot_layer[q] = r
        elif name == "rz":
            th = float(inst.operation.params[0])
            t = t_cost(th)
            tcount += t
            if t > 1:
                nonclifford += 1
                rot_layer[qs[0]] += 1
            elif t == 1:
                rot_layer[qs[0]] += 0  # a single T gate; not counted as a synthesised rotation
    return {"cx_count": cx_count, "cx_depth": max(cx_layer) if n else 0, "depth": int(tqc.depth()),
            "tcount": int(tcount), "nonclifford_rotations": nonclifford,
            "rot_depth": max(rot_layer) if n else 0, "gates": int(sum(ops.values()))}
