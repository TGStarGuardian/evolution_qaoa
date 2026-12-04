"""Validate evolved programs on held-out instances (same harness as evolution, more graphs, larger n).

  python3 validation/validate.py PROGRAM.py [PROGRAM2.py ...] --kind 3reg --n 12 --count 20 --out results/x.json

Instances come from the 'holdout-v1' seed namespace, never used during evolution. Reports per program:
noisy AR per level, ideal AR, cost metrics, oracle calls, and the same-graph delta vs fixed-angle QAOA.
For n > 16 the noisy simulation uses fewer trajectories (memory/time); exact max-cut by enumeration
is feasible up to n ~ 26 with numpy (GPU/large-memory instance for the upper end).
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

from qaoa_harness import harness as H  # noqa: E402
from qaoa_harness import metrics as M  # noqa: E402
from qaoa_harness import problems as P  # noqa: E402

NOISE = [1e-4, 1e-3, 3e-3, 1e-2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--kind", default="3reg")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--traj", type=int, default=64)
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mk = P.random_3reg if a.kind == "3reg" else P.random_sk
    insts = [mk(a.n, H.seed_from("holdout-v1", a.kind, a.n, i)) for i in range(a.count)]
    out = {"kind": a.kind, "n": a.n, "count": a.count, "noise": NOISE, "programs": {}}
    for prog in a.programs:
        rows = []
        for i, inst in enumerate(insts):
            t = time.time()
            rng = np.random.default_rng(5000 + i)
            try:
                r = H.run_on_instance(prog, inst, oracle_budget=a.budget, shots=1024, oracle_p2=1e-3,
                                      noise_levels=NOISE, trajectories=a.traj, rng=rng, timeout_s=1800)
            except H.ProgramError as e:
                rows.append({"error": str(e)})
                continue
            ref_t = M.compile_circuit(H.reference_circuit(inst, 3))
            ref = M.metrics(ref_t)
            r["ref_cx_depth"], r["ref_tcount"] = ref["cx_depth"], ref["tcount"]
            r["ref_ar_noisy"] = H.noisy_ars(inst, ref_t, NOISE, a.traj, np.random.default_rng(9000 + i))
            r["seconds"] = time.time() - t
            rows.append(r)
            print(Path(prog).name, i, round(float(np.mean(r["ar_noisy"])), 4),
                  round(float(np.mean(r["ar_noisy"]) - np.mean(r["ref_ar_noisy"])), 4), flush=True)
        out["programs"][str(prog)] = rows
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
