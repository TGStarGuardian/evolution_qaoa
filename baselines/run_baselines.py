"""Score all baselines on the held-out instance set.

  python3 baselines/run_baselines.py --kind 3reg --n 12 --count 20 --out results/baselines_3reg_n12.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines import baselines as B  # noqa: E402
from qaoa_harness import harness as H  # noqa: E402
from qaoa_harness import problems as P  # noqa: E402


def holdout(kind, n, count):
    mk = P.random_3reg if kind == "3reg" else P.random_sk
    return [mk(n, H.seed_from("holdout-v1", kind, n, i)) for i in range(count)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="3reg")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    insts = holdout(a.kind, a.n, a.count)
    train = [(P.random_3reg if a.kind == "3reg" else P.random_sk)(a.n, H.seed_from("lr-train", i))
             for i in range(8)]
    dg, db = B.tune_lr(train, 3)
    out = {"kind": a.kind, "n": a.n, "count": a.count, "lr_params": [dg, db], "rows": []}
    for i, inst in enumerate(insts):
        rng = np.random.default_rng(1000 + i)
        row = {"seed": inst.seed}
        for name, fn in [("fixed_p1", lambda: B.fixed_angle(inst, 1)), ("fixed_p2", lambda: B.fixed_angle(inst, 2)),
                         ("fixed_p3", lambda: B.fixed_angle(inst, 3)), ("lr_p3", lambda: B.lr_qaoa(inst, 3, dg, db)),
                         ("opt_p3", lambda: B.optimised_qaoa(inst, 3)), ("ma_p1", lambda: B.ma_qaoa(inst, 1)),
                         ("ws_p1", lambda: B.warm_start(inst, 1)), ("ws_p3", lambda: B.warm_start(inst, 3)),
                         ("adapt_l3", lambda: B.adapt_qaoa(inst, 3))]:
            if a.kind != "3reg" and name.startswith("fixed"):
                continue
            t = time.time()
            qc, meta = fn()
            r = B.score_circuit(inst, qc, rng)
            r.pop("probs_ideal")
            r["evals"] = meta.get("evals", 0)
            r["seconds"] = time.time() - t
            row[name] = r
        g = B.goemans_williamson(inst)
        row["gw"] = {"ar_mean": g["ar_mean"], "ar_best": g["ar_best"]}
        row["rqaoa"] = {str(p2): B.rqaoa(inst, rng, p2) for p2 in B.NOISE}
        out["rows"].append(row)
        print(i, {k: round(float(np.mean(v["ar_noisy"])), 4) for k, v in row.items() if isinstance(v, dict) and "ar_noisy" in v},
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
