"""Problem instances (weighted MaxCut), their local contexts and exact optima."""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np


@dataclass
class Instance:
    kind: str                 # "3reg" | "sk"
    n: int
    edges: list               # [(u, v, w)] with u < v
    seed: int
    colors: list = field(default_factory=list)   # edge colour classes (lists of edge indices)
    edge_ctx: list = field(default_factory=list)
    node_ctx: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    cmax: float = 0.0
    cmin: float = 0.0


def random_3reg(n: int, seed: int) -> Instance:
    g = nx.random_regular_graph(3, n, seed=int(seed))
    edges = sorted((min(u, v), max(u, v), 1.0) for u, v in g.edges())
    return _finish(Instance("3reg", n, edges, seed))


def random_sk(n: int, seed: int) -> Instance:
    rng = np.random.default_rng(seed)
    edges = [(i, j, float(rng.choice([-1.0, 1.0]))) for i in range(n) for j in range(i + 1, n)]
    return _finish(Instance("sk", n, edges, seed))


def _finish(inst: Instance) -> Instance:
    n = inst.n
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for k, (u, v, w) in enumerate(inst.edges):
        g.add_edge(u, v, w=w, k=k)
    # edge colouring via greedy colouring of the line graph (<= Delta+1 colours for cubic graphs)
    lg = nx.line_graph(g)
    col = nx.coloring.greedy_color(lg, strategy="largest_first")
    classes: dict[int, list[int]] = {}
    for (a, b), c in col.items():
        k = g.edges[a, b]["k"]
        classes.setdefault(c, []).append(k)
    inst.colors = [sorted(v) for _, v in sorted(classes.items())]
    tri = nx.triangles(g)
    deg = dict(g.degree())
    wabs = {v: sum(abs(g.edges[v, u]["w"]) for u in g.neighbors(v)) for v in g.nodes}
    inst.edge_ctx = []
    for (u, v, w) in inst.edges:
        common = len(set(g.neighbors(u)) & set(g.neighbors(v)))
        inst.edge_ctx.append({"w": w, "deg_min": min(deg[u], deg[v]), "deg_max": max(deg[u], deg[v]),
                              "triangles": common})
    inst.node_ctx = [{"degree": deg[v], "w_abs_sum": wabs[v], "triangles": tri[v]} for v in range(n)]
    degs = [deg[v] for v in range(n)]
    inst.info = {"kind": inst.kind, "n": n, "num_edges": len(inst.edges), "weighted": inst.kind != "3reg",
                 "degree_min": min(degs), "degree_max": max(degs), "degree_mean": float(np.mean(degs)),
                 "w_abs_mean": float(np.mean([abs(w) for _, _, w in inst.edges]))}
    cv = cut_vector(inst)
    inst.cmax, inst.cmin = float(cv.max()), float(cv.min())
    return inst


def zz_vectors(n: int, edges) -> np.ndarray:
    idx = np.arange(1 << n)
    s = 1 - 2 * ((idx[None, :] >> np.arange(n)[:, None]) & 1)   # (n, N) of +-1
    return np.stack([s[u] * s[v] for u, v, _ in edges]).astype(np.int8)


def cut_vector(inst: Instance) -> np.ndarray:
    """Cut value of every basis state (only for n <= ~24)."""
    n = inst.n
    idx = np.arange(1 << n, dtype=np.int64)
    c = np.zeros(1 << n)
    for u, v, w in inst.edges:
        c += w * (((idx >> u) ^ (idx >> v)) & 1)
    return c


def expected_cut(inst: Instance, probs: np.ndarray, readout: float = 0.0, cutvec=None) -> float:
    """E[cut] under the distribution, with independent symmetric readout error per bit."""
    if readout == 0.0:
        cv = cut_vector(inst) if cutvec is None else cutvec
        return float(probs @ cv)
    n = inst.n
    idx = np.arange(1 << n)
    total = 0.0
    f = (1 - 2 * readout) ** 2
    for u, v, w in inst.edges:
        zz = np.where(((idx >> u) ^ (idx >> v)) & 1, -1.0, 1.0)
        total += w * (1 - f * float(probs @ zz)) / 2
    return total


def approx_ratio(inst: Instance, cut: float) -> float:
    return (cut - inst.cmin) / (inst.cmax - inst.cmin)
