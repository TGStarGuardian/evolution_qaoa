"""State-of-the-art baselines scored with exactly the same compiler, noise model and metrics.

Baselines that need the graph (warm-start, ADAPT, RQAOA, ma-QAOA, per-instance optimised QAOA)
get it here; they are idealised in their favour: their angles are optimised on the exact,
noiseless expectation (no shot noise), and we only count the number of expectation evaluations
as their classical overhead.
"""
from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize

from qaoa_harness import metrics as M
from qaoa_harness import problems as P
from qaoa_harness import sim as S

NOISE = [1e-4, 1e-3, 3e-3, 1e-2]
FIXED = {1: ([0.616], [0.393]), 2: ([0.488, 0.898], [0.555, 0.293]),
         3: ([0.422, 0.798, 0.937], [0.609, 0.459, 0.235])}


# ------------------------------------------------------------------ fast exact simulation helpers
class Fast:
    def __init__(self, inst: P.Instance):
        self.inst = inst
        self.n = inst.n
        self.N = 1 << inst.n
        self.cv = P.cut_vector(inst)
        idx = np.arange(self.N)
        self.flip = [idx ^ (1 << q) for q in range(self.n)]
        self.sgn = [np.where((idx >> q) & 1, -1.0, 1.0) for q in range(self.n)]
        self.evals = 0

    def plus(self):
        return np.full(self.N, 1 / math.sqrt(self.N), dtype=complex)

    def cost(self, psi, g):
        return psi * np.exp(-1j * g * self.cv)

    def rx_all(self, psi, b):   # exp(-i b sum X)
        for q in range(self.n):
            psi = math.cos(b) * psi - 1j * math.sin(b) * psi[self.flip[q]]
        return psi

    def pauli(self, psi, ops):  # ops: list of (q, 'X'|'Y'|'Z')
        out = psi
        for q, p in ops:
            if p == "X":
                out = out[self.flip[q]]
            elif p == "Z":
                out = out * self.sgn[q]
            else:  # Y = i X Z
                out = 1j * (out * self.sgn[q])[self.flip[q]]
        return out

    def exp_pauli(self, psi, ops, a):  # exp(-i a P), P^2 = I
        return math.cos(a) * psi - 1j * math.sin(a) * self.pauli(psi, ops)

    def energy(self, psi):
        self.evals += 1
        return float(np.abs(psi) ** 2 @ self.cv)


# ------------------------------------------------------------------ scoring of a concrete circuit
def score_circuit(inst: P.Instance, qc: QuantumCircuit, rng, trajectories=64) -> dict:
    tqc = M.compile_circuit(qc)
    met = M.metrics(tqc)
    C = S.from_qiskit(tqc)
    ideal = S.ideal_probs(C)
    cv = P.cut_vector(inst)
    res = dict(met)
    res["ar_ideal"] = P.approx_ratio(inst, float(ideal @ cv))
    res["ar_noisy"] = []
    for p2 in NOISE:
        pr = S.noisy_probs(C, p2 / 10, p2, trajectories, rng, ideal=ideal)
        res["ar_noisy"].append(P.approx_ratio(inst, P.expected_cut(inst, pr, readout=p2)))
    res["probs_ideal"] = ideal
    return res


def qaoa_circuit(inst, gammas, betas, init=None, mixer=None):
    qc = QuantumCircuit(inst.n)
    if init is None:
        qc.h(range(inst.n))
    else:
        init(qc)
    for g, b in zip(gammas, betas):
        for cls in inst.colors:
            for e in cls:
                u, v, w = inst.edges[e]
                qc.rzz(-g * w, u, v)
        if mixer is None:
            for q in range(inst.n):
                qc.rx(2 * b, q)
        else:
            mixer(qc, b)
    return qc


# ------------------------------------------------------------------ baselines
def fixed_angle(inst, p):
    g, b = FIXED[p]
    return qaoa_circuit(inst, g, b), {"evals": 0}


def lr_qaoa(inst, p, dg, db):
    g = [dg * (k + 1) / p for k in range(p)]
    b = [db * (1 - k / p) for k in range(p)]
    return qaoa_circuit(inst, g, b), {"evals": 0}


def tune_lr(insts, p):
    def f(x):
        tot = 0
        for inst in insts:
            F = Fast(inst)
            psi = F.plus()
            for k in range(p):
                psi = F.cost(psi, x[0] * (k + 1) / p)
                psi = F.rx_all(psi, x[1] * (1 - k / p))
            tot += P.approx_ratio(inst, F.energy(psi))
        return -tot / len(insts)
    best = None
    for dg in np.linspace(0.3, 1.2, 10):
        for db in np.linspace(0.3, 1.0, 8):
            v = f([dg, db])
            if best is None or v < best[0]:
                best = (v, dg, db)
    r = minimize(f, [best[1], best[2]], method="Nelder-Mead")
    return float(r.x[0]), float(r.x[1])


def optimised_qaoa(inst, p):
    F = Fast(inst)

    def f(x):
        psi = F.plus()
        for k in range(p):
            psi = F.cost(psi, x[k])
            psi = F.rx_all(psi, x[p + k])
        return -F.energy(psi)
    g, b = FIXED[p]
    best = None
    rng = np.random.default_rng(inst.seed)
    for t in range(5):
        x0 = np.array(g + b) + (0 if t == 0 else rng.normal(0, 0.15, 2 * p))
        r = minimize(f, x0, method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    return qaoa_circuit(inst, x[:p], x[p:]), {"evals": F.evals}


def ma_qaoa(inst, p=1):
    """Multi-angle QAOA (Herrman et al. 2022): one angle per edge and per qubit per layer."""
    F = Fast(inst)
    m, n = len(inst.edges), inst.n
    idx = np.arange(F.N)
    ecut = [(((idx >> u) ^ (idx >> v)) & 1) * w for u, v, w in inst.edges]

    def state(x):
        psi = F.plus()
        for k in range(p):
            ga = x[k * (m + n): k * (m + n) + m]
            be = x[k * (m + n) + m:(k + 1) * (m + n)]
            ph = np.zeros(F.N)
            for e in range(m):
                ph += ga[e] * ecut[e]
            psi = psi * np.exp(-1j * ph)
            for q in range(n):
                psi = math.cos(be[q]) * psi - 1j * math.sin(be[q]) * psi[F.flip[q]]
        return psi
    g0, b0 = FIXED[p]
    x0 = np.concatenate([np.concatenate([np.full(m, g0[k]), np.full(n, b0[k])]) for k in range(p)])
    best = None
    rng = np.random.default_rng(inst.seed)
    for t in range(3):
        r = minimize(lambda x: -F.energy(state(x)), x0 + (0 if t == 0 else rng.normal(0, 0.2, len(x0))),
                     method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for k in range(p):
        ga = x[k * (m + n): k * (m + n) + m]
        be = x[k * (m + n) + m:(k + 1) * (m + n)]
        for cls in inst.colors:
            for e in cls:
                u, v, w = inst.edges[e]
                qc.rzz(-ga[e] * w, u, v)
        for q in range(n):
            qc.rx(2 * be[q], q)
    return qc, {"evals": F.evals}


def goemans_williamson(inst, samples=1000, seed=0):
    import cvxpy as cp
    n = inst.n
    X = cp.Variable((n, n), PSD=True)
    obj = sum(w * (1 - X[u, v]) / 2 for u, v, w in inst.edges)
    cp.Problem(cp.Maximize(obj), [cp.diag(X) == 1]).solve(solver=cp.SCS, eps=1e-6)
    vals, vecs = np.linalg.eigh(X.value)
    V = vecs * np.sqrt(np.clip(vals, 0, None))
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(samples, n))
    s = np.sign(r @ V.T)
    s[s == 0] = 1
    cuts = np.array([sum(w * (si[u] != si[v]) for u, v, w in inst.edges) for si in s])
    ars = (cuts - inst.cmin) / (inst.cmax - inst.cmin)
    best = s[int(np.argmax(cuts))]
    return {"ar_mean": float(ars.mean()), "ar_best": float(ars.max()), "best_cut": (best > 0).astype(int)}


def warm_start(inst, p, eps=0.25):
    """WS-QAOA (Egger, Marecek, Woerner, Quantum 5, 479 (2021)), GW-rounded, regularised."""
    gw = goemans_williamson(inst)
    c = np.where(gw["best_cut"] == 1, 1 - eps, eps)
    th = 2 * np.arcsin(np.sqrt(c))
    F = Fast(inst)

    def ry_all(psi, angs):
        for q in range(inst.n):
            a = angs[q] / 2
            # RY(t) = cos(t/2) I - i sin(t/2) Y
            psi = math.cos(a) * psi - 1j * math.sin(a) * F.pauli(psi, [(q, "Y")])
        return psi

    def rz_all(psi, ang):
        for q in range(inst.n):
            psi = psi * np.exp(-0.5j * ang * F.sgn[q])
        return psi

    def state(x):
        psi = np.zeros(F.N, dtype=complex)
        psi[0] = 1
        psi = ry_all(psi, th)
        for k in range(p):
            psi = F.cost(psi, x[k])
            psi = ry_all(psi, -th)
            psi = rz_all(psi, -2 * x[p + k])
            psi = ry_all(psi, th)
        return psi
    g, b = FIXED[p]
    best = None
    for x0 in (np.array(g + b), np.array([0.3] * p + [0.3] * p)):
        r = minimize(lambda x: -F.energy(state(x)), x0, method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    x = best.x

    def init(qc):
        for q in range(inst.n):
            qc.ry(th[q], q)

    def mixer(qc, beta):
        for q in range(inst.n):
            qc.ry(-th[q], q)
            qc.rz(-2 * beta, q)
            qc.ry(th[q], q)
    return qaoa_circuit(inst, x[:p], x[p:], init=init, mixer=mixer), {"evals": F.evals, "gw": gw}


def adapt_qaoa(inst, max_layers=3, cx_depth_cap=24):
    """ADAPT-QAOA (Zhu et al., PRR 4, 033029 (2022)) with a pool of single-qubit X/Y, global X/Y
    and edge XX/YY mixers; layers added greedily by energy gradient, all angles re-optimised."""
    F = Fast(inst)
    n = inst.n
    pool = [("X_all", None), ("Y_all", None)]
    pool += [("X", q) for q in range(n)] + [("Y", q) for q in range(n)]
    pool += [("XX", e) for e in range(len(inst.edges))] + [("YY", e) for e in range(len(inst.edges))]

    def apply_mixer(psi, op, b):
        kind, a = op
        if kind == "X_all":
            for q in range(n):
                psi = F.exp_pauli(psi, [(q, "X")], b)
        elif kind == "Y_all":
            for q in range(n):
                psi = F.exp_pauli(psi, [(q, "Y")], b)
        elif kind in ("X", "Y"):
            psi = F.exp_pauli(psi, [(a, kind)], b)
        else:
            u, v, _ = inst.edges[a]
            psi = F.exp_pauli(psi, [(u, kind[0]), (v, kind[0])], b)
        return psi

    def state(ops, x):
        p = len(ops)
        psi = F.plus()
        for k in range(p):
            psi = F.cost(psi, x[k])
            psi = apply_mixer(psi, ops[k], x[p + k])
        return psi

    ops, x = [], np.array([])
    gamma0 = 0.01
    for layer in range(max_layers):
        # gradient of E wrt mixer angle at 0 after a small cost step (as in ADAPT-QAOA)
        base = state(ops, x) if ops else F.plus()
        base = F.cost(base, gamma0)
        grads = []
        for op in pool:
            d = 1e-4
            ep = F.energy(apply_mixer(base, op, d))
            em = F.energy(apply_mixer(base, op, -d))
            grads.append(abs(ep - em) / (2 * d))
        op = pool[int(np.argmax(grads))]
        ops.append(op)
        p = len(ops)
        x0 = np.concatenate([x[:p - 1], [gamma0], x[p - 1:], [0.0]]) if len(x) else np.array([gamma0, 0.0])
        best = None
        for xs in [x0, x0 + np.random.default_rng(layer).normal(0, 0.2, len(x0))]:
            r = minimize(lambda z: -F.energy(state(ops, z)), xs, method="BFGS")
            if best is None or r.fun < best.fun:
                best = r
        x = best.x
    p = len(ops)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for k in range(p):
        for cls in inst.colors:
            for e in cls:
                u, v, w = inst.edges[e]
                qc.rzz(-x[k] * w, u, v)
        kind, a = ops[k]
        b = x[p + k]
        if kind == "X_all":
            for q in range(n):
                qc.rx(2 * b, q)
        elif kind == "Y_all":
            for q in range(n):
                qc.ry(2 * b, q)
        elif kind == "X":
            qc.rx(2 * b, a)
        elif kind == "Y":
            qc.ry(2 * b, a)
        else:
            u, v, _ = inst.edges[a]
            (qc.rxx if kind == "XX" else qc.ryy)(2 * b, u, v)
    return qc, {"evals": F.evals, "ops": [o[0] for o in ops]}


def rqaoa(inst, rng, p2=0.0, n_c=4):
    """RQAOA (Bravyi et al., PRL 125, 260505 (2020)), p = 1. Correlations estimated from the
    exact (optionally noisy) output distribution of the p=1 circuit on the reduced instance.
    Returns the final cut's AR and the largest per-round circuit cost."""
    n0 = inst.n
    # variables: each original node maps to (representative, sign)
    edges = {(u, v): w for u, v, w in inst.edges}
    alive = list(range(n0))
    rel = {v: (v, 1) for v in range(n0)}
    evals = 0
    rounds = 0
    worst = {"cx_depth": 0, "tcount": 0, "cx_count": 0}
    while len(alive) > n_c and edges:
        lab = {v: i for i, v in enumerate(alive)}
        red_edges = sorted((lab[u], lab[v], w) for (u, v), w in edges.items() if abs(w) > 1e-12)
        if not red_edges:
            break
        red = P._finish(P.Instance("sk", len(alive), [(min(a, b), max(a, b), w) for a, b, w in red_edges], 0))
        F = Fast(red)

        def f(x):
            psi = F.rx_all(F.cost(F.plus(), x[0]), x[1])
            return -F.energy(psi)
        best = min((minimize(f, x0, method="Nelder-Mead") for x0 in ([0.4, 0.4], [-0.4, 0.4], [0.8, 0.2])),
                   key=lambda r: r.fun)
        evals += F.evals
        qc = qaoa_circuit(red, [best.x[0]], [best.x[1]])
        tqc = M.compile_circuit(qc)
        met = M.metrics(tqc)
        for k in worst:
            worst[k] = max(worst[k], met[k])
        C = S.from_qiskit(tqc)
        pr = S.noisy_probs(C, p2 / 10, p2, 32, rng) if p2 > 0 else S.ideal_probs(C)
        idx = np.arange(len(pr))
        bestc, bestm = None, 0
        for a, b, w in red.edges:
            zz = float(pr @ np.where(((idx >> a) ^ (idx >> b)) & 1, -1.0, 1.0)) * (1 - 2 * p2) ** 2
            if abs(zz) > abs(bestm):
                bestm, bestc = zz, (a, b)
        a, b = bestc
        va, vb = alive[a], alive[b]
        s = 1 if bestm > 0 else -1
        # eliminate vb: z_vb = s * z_va
        for v in range(n0):
            r, sg = rel[v]
            if r == vb:
                rel[v] = (va, sg * s)
        new = {}
        for (u, v), w in edges.items():
            uu, vv, ww = u, v, w
            if uu == vb:
                uu, ww = va, ww * s
            if vv == vb:
                vv, ww = va, ww * s
            if uu == vv:
                continue
            key = (min(uu, vv), max(uu, vv))
            new[key] = new.get(key, 0.0) + ww
        edges = new
        alive.remove(vb)
        rounds += 1
    # brute force the remaining variables
    best_val, best_assign = -1e18, None
    for mask in range(1 << len(alive)):
        z = {v: (1 if (mask >> i) & 1 else -1) for i, v in enumerate(alive)}
        full = [z[rel[v][0]] * rel[v][1] for v in range(n0)]
        cut = sum(w * (full[u] != full[v]) for u, v, w in inst.edges)
        if cut > best_val:
            best_val, best_assign = cut, full
    return {"ar": P.approx_ratio(inst, best_val), "rounds": rounds, "evals": evals, **worst}
