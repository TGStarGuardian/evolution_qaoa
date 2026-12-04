"""Fast batched noisy state-vector simulator for circuits in the basis {cx, rz, sx, x}.

Noise model (per Q6 of the design): depolarizing error after every physical gate,
  - cx: two-qubit depolarizing with probability p2 (uniform over the 15 non-identity Paulis)
  - sx, x: one-qubit depolarizing with probability p1 (uniform over X, Y, Z)
  - rz: virtual (error-free), as on superconducting hardware
plus symmetric readout error r on every measured bit (applied analytically / at sampling).

The noisy output distribution is computed as an exact mixture:
  P0 * |psi_ideal|^2 + (1 - P0) * E[ |psi_traj|^2  | at least one error ]
where P0 is the probability that no error occurs. Conditional trajectories are drawn by
sampling the position of the first error exactly and later errors independently, which
gives low variance at weak noise. Qubit q is bit q of the basis-state index (Qiskit order).
"""
from __future__ import annotations

import numpy as np

SX_A = (1 + 1j) / 2
SX_B = (1 - 1j) / 2


class Compiled:
    """A circuit in {cx, rz, sx, x} prepared for simulation."""

    def __init__(self, n: int, ops: list[tuple]):
        self.n = n
        self.N = 1 << n
        self.ops = ops  # ("cx", c, t) | ("rz", q, theta) | ("sx", q) | ("x", q)
        idx = np.arange(self.N)
        self.flip = [idx ^ (1 << q) for q in range(n)]
        self.bit = [((idx >> q) & 1).astype(bool) for q in range(n)]
        self.sign = [np.where(b, -1.0, 1.0) for b in self.bit]
        self._cx_perm = {}

    def cx_perm(self, c, t):
        key = (c, t)
        if key not in self._cx_perm:
            idx = np.arange(self.N)
            self._cx_perm[key] = np.where(self.bit[c], idx ^ (1 << t), idx)
        return self._cx_perm[key]


def from_qiskit(qc) -> Compiled:
    ops = []
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name == "cx":
            ops.append(("cx", qs[0], qs[1]))
        elif name == "rz":
            ops.append(("rz", qs[0], float(inst.operation.params[0])))
        elif name in ("sx", "x"):
            ops.append((name, qs[0]))
        elif name in ("barrier", "id", "delay"):
            continue
        else:
            raise ValueError(f"unsupported gate after transpile: {name}")
    return Compiled(qc.num_qubits, ops)


def _apply_gate(C: Compiled, psi: np.ndarray, op) -> np.ndarray:
    kind = op[0]
    if kind == "rz":
        q, th = op[1], op[2]
        ph = np.where(C.bit[q], np.exp(0.5j * th), np.exp(-0.5j * th))
        psi *= ph
        return psi
    if kind == "sx":
        q = op[1]
        return SX_A * psi + SX_B * psi[:, C.flip[q]]
    if kind == "x":
        return psi[:, C.flip[op[1]]]
    if kind == "cx":
        return psi[:, C.cx_perm(op[1], op[2])]
    raise ValueError(kind)


def _apply_pauli(C: Compiled, psi: np.ndarray, rows: np.ndarray, q: int, pauli: int) -> None:
    """pauli: 1=X, 2=Y, 3=Z on qubit q for the given trajectory rows (global phases dropped)."""
    sub = psi[rows]
    if pauli in (1, 2):
        sub = sub[:, C.flip[q]]
    if pauli in (2, 3):
        sub = sub * C.sign[q]
    psi[rows] = sub


def _error_probs(C: Compiled, p1: float, p2: float) -> np.ndarray:
    pr = np.zeros(len(C.ops))
    for k, op in enumerate(C.ops):
        if op[0] == "cx":
            pr[k] = p2
        elif op[0] in ("sx", "x"):
            pr[k] = p1
    return pr


def ideal_probs(C: Compiled) -> np.ndarray:
    psi = np.zeros((1, C.N), dtype=np.complex128)
    psi[0, 0] = 1.0
    for op in C.ops:
        psi = _apply_gate(C, psi, op)
    return np.abs(psi[0]) ** 2


def noisy_probs(C: Compiled, p1: float, p2: float, trajectories: int, rng: np.random.Generator,
                ideal: np.ndarray | None = None) -> np.ndarray:
    """Exact-mixture estimate of the noisy output distribution (before readout error)."""
    if ideal is None:
        ideal = ideal_probs(C)
    pr = _error_probs(C, p1, p2)
    if pr.sum() == 0 or trajectories <= 0:
        return ideal
    log_keep = np.log1p(-pr)
    P0 = float(np.exp(log_keep.sum()))
    if 1 - P0 < 1e-12:
        return ideal
    # first-error position distribution: p_k * prod_{j<k}(1-p_j)
    prefix = np.concatenate([[0.0], np.cumsum(log_keep)[:-1]])
    w = pr * np.exp(prefix)
    w = w / w.sum()
    B = trajectories
    first = rng.choice(len(pr), size=B, p=w)
    errs: dict[int, list[int]] = {}
    for b in range(B):
        k0 = first[b]
        errs.setdefault(k0, []).append(b)
        later = np.nonzero(rng.random(len(pr) - k0 - 1) < pr[k0 + 1:])[0] + k0 + 1
        for k in later:
            errs.setdefault(int(k), []).append(b)
    psi = np.zeros((B, C.N), dtype=np.complex128)
    psi[:, 0] = 1.0
    for k, op in enumerate(C.ops):
        psi = _apply_gate(C, psi, op)
        rows = errs.get(k)
        if rows:
            rows = np.asarray(rows)
            if op[0] == "cx":
                paulis = rng.integers(1, 16, size=len(rows))  # 4*a + b, (a,b) != (0,0)
                for qi, digit in ((op[1], paulis // 4), (op[2], paulis % 4)):
                    for pv in (1, 2, 3):
                        sel = rows[digit == pv]
                        if len(sel):
                            _apply_pauli(C, psi, sel, qi, pv)
            else:
                paulis = rng.integers(1, 4, size=len(rows))
                for pv in (1, 2, 3):
                    sel = rows[paulis == pv]
                    if len(sel):
                        _apply_pauli(C, psi, sel, op[1], pv)
    traj = (np.abs(psi) ** 2).mean(axis=0)
    return P0 * ideal + (1 - P0) * traj
