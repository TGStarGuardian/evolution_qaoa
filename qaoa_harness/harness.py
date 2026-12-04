"""Parent-side harness: runs an evolved program in a sandboxed child, assembles its circuits
on hidden instances, and scores them. All circuit execution happens here, never in the child.
"""
from __future__ import annotations

import ast
import hashlib
import multiprocessing as mp
import os
import time

import numpy as np
from qiskit import QuantumCircuit

from . import metrics as M
from . import problems as P
from . import sim as S

ALLOWED_IMPORTS = {"math", "cmath", "numpy", "scipy", "random", "itertools", "functools", "collections"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "input", "breakpoint", "memoryview", "setattr", "delattr"}
MAX_P = 12
MAX_PARAMS = 256
MAX_GATES_PER_CALL = 64


class ProgramError(Exception):
    pass


def static_check(source: str) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise ProgramError(f"syntax error: {e}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ProgramError(f"import of {a.name!r} is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise ProgramError(f"import from {node.module!r} is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise ProgramError(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ProgramError(f"dunder attribute access {node.attr!r} is not allowed")


class Child:
    """A sandboxed program process with a re-entrant RPC channel."""

    def __init__(self, program_path: str, mem_mb: int = 1500, timeout_s: float = 120.0):
        from . import child as child_mod
        ctx = mp.get_context("spawn")
        self.conn, child_conn = ctx.Pipe()
        saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("EVOLVER_")}
        try:
            self.proc = ctx.Process(target=child_mod.main, args=(child_conn, program_path, mem_mb), daemon=True)
            self.proc.start()
        finally:
            os.environ.update(saved)
        self.deadline = time.monotonic() + timeout_s
        self.cache: dict = {}
        self.calls = 0
        msg = self._recv()
        if msg[0] != "ready":
            raise ProgramError(msg[1])

    def _recv(self):
        left = self.deadline - time.monotonic()
        if left <= 0 or not self.conn.poll(left):
            self.close()
            raise ProgramError("program exceeded its time limit")
        try:
            return self.conn.recv()
        except EOFError:
            raise ProgramError("program process died (memory limit or crash)")

    def call(self, fname, *args):
        key = (fname, repr(args))
        if key in self.cache:
            return self.cache[key]
        self.conn.send(("call", fname, args))
        msg = self._recv()
        if msg[0] != "ok":
            raise ProgramError(msg[1] if msg[0] == "error" else f"unexpected reply {msg[0]}")
        self.cache[key] = msg[1]
        self.calls += 1
        return msg[1]

    def cpu(self) -> float:
        self.conn.send(("cpu",))
        return self._recv()[1]

    def close(self):
        try:
            self.conn.send(("quit",))
        except Exception:
            pass
        self.proc.join(timeout=1)
        if self.proc.is_alive():
            self.proc.kill()


def _ctx_key(d: dict) -> tuple:
    return tuple(sorted(d.items()))


def assemble(child: Child, inst: P.Instance, theta: list, p: int) -> QuantumCircuit:
    if len(theta) > MAX_PARAMS or not all(np.isfinite(theta)):
        raise ProgramError("theta must be at most 256 finite numbers")
    th = tuple(theta)
    qc = QuantumCircuit(inst.n)

    def put(gates, qubits, arity):
        if not isinstance(gates, list) or len(gates) > MAX_GATES_PER_CALL:
            raise ProgramError(f"a template must return a list of at most {MAX_GATES_PER_CALL} gates")
        for g in gates:
            try:
                name, qs, ang = M.check_gate(g, arity)
            except M.GateError as e:
                raise ProgramError(str(e))
            M.append(qc, name, [qubits[q] for q in qs], ang)

    def node_pass(fname, layer):
        for v in range(inst.n):
            args = (th, dict(inst.node_ctx[v])) if layer is None else (dict(layer), th, dict(inst.node_ctx[v]))
            put(child.call(fname, *args), [v], 1)

    def edge_pass(fname, layer):
        for cls in inst.colors:
            for k in cls:
                u, v, _ = inst.edges[k]
                args = (th, dict(inst.edge_ctx[k])) if layer is None else (dict(layer), th, dict(inst.edge_ctx[k]))
                put(child.call(fname, *args), [u, v], 2)

    node_pass("initial_node", None)
    edge_pass("initial_edge", None)
    for k in range(p):
        layer = {"index": k, "p": p}
        edge_pass("cost_edge", layer)
        edge_pass("mixer_edge", layer)
        node_pass("mixer_node", layer)
    return qc


def reference_circuit(inst: P.Instance, p: int = 3) -> QuantumCircuit:
    """Standard QAOA, p layers, generic angles (used only for cost references)."""
    qc = QuantumCircuit(inst.n)
    qc.h(range(inst.n))
    gam = [0.422, 0.798, 0.937, 1.0, 1.1, 1.2][:p]
    bet = [0.609, 0.459, 0.235, 0.2, 0.15, 0.1][:p]
    for k in range(p):
        for cls in inst.colors:
            for e in cls:
                u, v, w = inst.edges[e]
                qc.rzz(-gam[k] * w, u, v)
        for q in range(inst.n):
            qc.rx(2 * bet[k], q)
    return qc


class Oracle:
    def __init__(self, inst, budget, shots, p2, rng, trajectories=16):
        self.inst, self.budget, self.shots, self.p2, self.rng = inst, budget, shots, p2, rng
        self.trajectories = trajectories
        self.calls = 0
        self.total_shots = 0
        self.wabs = sum(abs(w) for _, _, w in inst.edges)
        self.cutvec = P.cut_vector(inst)

    def __call__(self, child, theta, p):
        if self.calls >= self.budget:
            return None, f"oracle budget of {self.budget} calls exhausted"
        self.calls += 1
        self.total_shots += self.shots
        qc = assemble(child, self.inst, theta, p)
        C = S.from_qiskit(M.compile_circuit(qc))
        probs = S.noisy_probs(C, self.p2 / 10, self.p2, self.trajectories, self.rng)
        probs = np.clip(probs, 0, None)
        probs /= probs.sum()
        counts = self.rng.multinomial(self.shots, probs)
        idx = np.repeat(np.arange(len(probs)), counts)
        # readout error: flip each bit independently with prob = p2
        flips = (self.rng.random((len(idx), self.inst.n)) < self.p2) @ (1 << np.arange(self.inst.n))
        idx = idx ^ flips
        return float(self.cutvec[idx].mean() / self.wabs), None


def run_on_instance(program_path: str, inst: P.Instance, *, oracle_budget: int, shots: int,
                    oracle_p2: float, noise_levels: list, trajectories: int, rng, timeout_s: float):
    """Returns a dict of per-instance results, or raises ProgramError."""
    child = Child(program_path, timeout_s=timeout_s)
    try:
        st = child.call("structure", dict(inst.info))
        p = int(st.get("p", 0))
        if not 0 <= p <= MAX_P:
            raise ProgramError(f"structure()['p'] must be in 0..{MAX_P}")
        info = dict(inst.info, p=p, oracle_budget=oracle_budget, shots=shots)
        orc = Oracle(inst, oracle_budget, shots, oracle_p2, rng)
        child.conn.send(("schedule", info))
        while True:
            msg = child._recv()
            if msg[0] == "oracle":
                val, err = orc(child, msg[1], p)
                child.conn.send(("oracle_result", val, err))
            elif msg[0] == "ok":   # stray reply cannot happen; guard anyway
                continue
            elif msg[0] == "theta":
                theta = msg[1]
                break
            else:
                raise ProgramError(msg[1])
        qc = assemble(child, inst, theta, p)
        cpu = child.cpu()
    finally:
        child.close()
    tqc = M.compile_circuit(qc)
    met = M.metrics(tqc)
    C = S.from_qiskit(tqc)
    ideal = S.ideal_probs(C)
    cutvec = P.cut_vector(inst)
    res = dict(met)
    res["ar_ideal"] = P.approx_ratio(inst, float(ideal @ cutvec))
    res["p_opt_ideal"] = float(ideal[cutvec >= inst.cmax - 1e-9].sum())
    ars = []
    for p2 in noise_levels:
        probs = S.noisy_probs(C, p2 / 10, p2, trajectories, rng, ideal=ideal)
        ars.append(P.approx_ratio(inst, P.expected_cut(inst, probs, readout=p2)))
    res["ar_noisy"] = ars
    res["oracle_calls"] = orc.calls
    res["shots"] = orc.total_shots
    res["classical_cpu_s"] = cpu
    res["p"] = p
    res["theta"] = theta
    return res


def noisy_ars(inst, tqc, noise_levels, trajectories, rng):
    C = S.from_qiskit(tqc)
    ideal = S.ideal_probs(C)
    out = []
    for p2 in noise_levels:
        probs = S.noisy_probs(C, p2 / 10, p2, trajectories, rng, ideal=ideal)
        out.append(P.approx_ratio(inst, P.expected_cut(inst, probs, readout=p2)))
    return out


def seed_from(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little")
