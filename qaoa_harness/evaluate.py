"""zioqevolve Stage entry point.

usage: python -m qaoa_harness.evaluate {smoke|full}
Reads EVOLVER_PROGRAM / EVOLVER_RESULT / EVOLVER_PROGRAM_ID / EVOLVER_ATTEMPT.

Scoring (frozen after the shakedown, see README):
  full stage: K=6 fresh random 3-regular graphs, n=12. For each graph the program's schedule()
  may query a noisy, shot-sampled oracle (p2=1e-3, 1024 shots, <=32 calls). The final circuit
  is compiled to {cx, rz, sx, x} (all-to-all) and simulated exactly-noiseless and under
  depolarizing noise p2 in {1e-4, 1e-3, 3e-3, 1e-2} (p1 = p2/10, readout = p2).
  Hard limits (relative to standard p=3 QAOA on the same graph): cx_depth <= ref, T-count <= ref.
  score = mean over graphs of [mean noisy AR - mean noisy AR of fixed-angle p=3 QAOA on the SAME
          graph] - 0.01 * oracle_calls / 32   (control variate: removes graph-to-graph variance)
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

from . import harness as H
from . import metrics as M
from . import problems as P

NOISE = [1e-4, 1e-3, 3e-3, 1e-2]
CONFIG = {
    "smoke": dict(n=8, K=1, budget=4, traj=8, timeout=60),
    "full": dict(n=12, K=6, budget=32, traj=48, timeout=300),
}


def write(path, passed, scores=None, feedback=""):
    with open(path, "w") as f:
        json.dump({"passed": passed, "scores": scores or {}, "feedback": feedback[:3000]}, f)


def mean_se(xs):
    xs = np.asarray(xs, float)
    se = float(xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0
    return {"value": float(xs.mean()), "stderr": se, "n": int(len(xs))}


def evaluate(program_path, mode, pid="local", attempt="0", kind="3reg"):
    cfg = CONFIG[mode]
    src = open(program_path).read()
    H.static_check(src)
    rows = []
    t0 = time.time()
    for k in range(cfg["K"]):
        seed = H.seed_from("evo-v1", pid, attempt, mode, k)
        inst = P.random_3reg(cfg["n"], seed) if kind == "3reg" else P.random_sk(cfg["n"], seed)
        rng = np.random.default_rng(seed + 1)
        r = H.run_on_instance(program_path, inst, oracle_budget=cfg["budget"], shots=1024, oracle_p2=1e-3,
                              noise_levels=NOISE, trajectories=cfg["traj"], rng=rng, timeout_s=cfg["timeout"])
        ref_t = M.compile_circuit(H.reference_circuit(inst, 3))
        ref = M.metrics(ref_t)
        r["ref_cx_depth"], r["ref_tcount"] = ref["cx_depth"], ref["tcount"]
        # control variate: fixed-angle p=3 QAOA on the same graph and noise levels
        r["ref_ar_noisy"] = H.noisy_ars(inst, ref_t, NOISE, cfg["traj"], np.random.default_rng(seed + 2))
        rows.append(r)
    return rows, time.time() - t0


def summarize(rows, mode):
    budget = CONFIG[mode]["budget"]
    ar_mean = [float(np.mean(r["ar_noisy"])) for r in rows]
    sc = {
        "ar_noisy_mean": mean_se(ar_mean),
        "ar_ideal": mean_se([r["ar_ideal"] for r in rows]),
        "p_opt_ideal": float(np.mean([r["p_opt_ideal"] for r in rows])),
        "cx_count": float(np.mean([r["cx_count"] for r in rows])),
        "cx_depth": float(np.mean([r["cx_depth"] for r in rows])),
        "tcount": float(np.mean([r["tcount"] for r in rows])),
        "rot_depth": float(np.mean([r["rot_depth"] for r in rows])),
        "cx_depth_ratio": float(np.mean([r["cx_depth"] / r["ref_cx_depth"] for r in rows])),
        "tcount_ratio": float(np.mean([r["tcount"] / r["ref_tcount"] for r in rows])),
        "oracle_calls": float(np.mean([r["oracle_calls"] for r in rows])),
        "classical_cpu_s": float(np.mean([r["classical_cpu_s"] for r in rows])),
        "layers_p": float(np.mean([r["p"] for r in rows])),
    }
    for i, p2 in enumerate(NOISE):
        sc[f"ar_p2_{p2:g}"] = float(np.mean([r["ar_noisy"][i] for r in rows]))
    pen = 0.01 * sc["oracle_calls"] / budget
    delta = [float(np.mean(r["ar_noisy"]) - np.mean(r["ref_ar_noisy"])) for r in rows]
    sc["delta_ar_vs_fixed_qaoa"] = mean_se(delta)
    d = sc["delta_ar_vs_fixed_qaoa"]
    sc["score"] = {"value": d["value"] - pen, "stderr": d["stderr"], "n": d["n"]}
    viol = []
    if sc["cx_depth_ratio"] > 1.0 + 1e-9:
        viol.append(f"cx_depth {sc['cx_depth']:.1f} exceeds the p=3 QAOA reference (ratio {sc['cx_depth_ratio']:.2f} > 1)")
    if sc["tcount_ratio"] > 1.0 + 1e-9:
        viol.append(f"T-count {sc['tcount']:.0f} exceeds the p=3 QAOA reference (ratio {sc['tcount_ratio']:.2f} > 1)")
    fb = (f"delta noisy AR vs fixed-angle p=3 QAOA on the same graphs: {d['value']:+.4f} +- {d['stderr']:.4f}; "
          f"noisy AR by p2 {NOISE}: " + ", ".join(f"{sc[f'ar_p2_{p:g}']:.4f}" for p in NOISE)
          + f"; ideal AR {sc['ar_ideal']['value']:.4f}; P(opt) {sc['p_opt_ideal']:.3f}; "
          f"cx {sc['cx_count']:.0f} (depth {sc['cx_depth']:.1f}, ratio {sc['cx_depth_ratio']:.2f}); "
          f"T-count {sc['tcount']:.0f} (ratio {sc['tcount_ratio']:.2f}); "
          f"oracle calls {sc['oracle_calls']:.1f}/{budget}; layers p={sc['layers_p']:.1f}")
    return sc, viol, fb


def main():
    mode = sys.argv[1]
    prog = os.environ["EVOLVER_PROGRAM"]
    out = os.environ["EVOLVER_RESULT"]
    pid = os.environ.get("EVOLVER_PROGRAM_ID", "local")
    att = os.environ.get("EVOLVER_ATTEMPT", "0")
    try:
        rows, dt = evaluate(prog, mode, pid, att)
        sc, viol, fb = summarize(rows, mode)
        sc["eval_seconds"] = dt
        if viol:
            write(out, False, sc, "HARD LIMIT VIOLATED: " + "; ".join(viol) + ". " + fb)
        else:
            write(out, True, sc, fb)
    except (H.ProgramError, M.GateError) as e:
        write(out, False, {}, f"program error: {e}")
    except Exception:
        write(out, False, {}, "evaluator error:\n" + traceback.format_exc(limit=6))


if __name__ == "__main__":
    main()
