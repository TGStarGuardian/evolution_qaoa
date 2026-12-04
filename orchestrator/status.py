"""Summarise a run: counts by model/status, top programs and their key scores.
usage: python3 orchestrator/status.py RUN_DIR [TOP]"""
import sqlite3
import sys
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
top = int(sys.argv[2]) if len(sys.argv) > 2 else 8
c = sqlite3.connect(run / "run.sqlite")
rows = c.execute("select id, status, model_id, fitness, rationale from program").fetchall()
print("programs:", len(rows), dict(Counter(r[1] for r in rows)))
print("by model:", dict(Counter(r[2] for r in rows if r[2])))
KEYS = ["delta_ar_vs_fixed_qaoa", "ar_ideal", "ar_p2_0.001", "ar_p2_0.01", "tcount_ratio", "cx_depth_ratio",
        "oracle_calls", "layers_p"]


def scores(pid):
    q = ("select s.name, avg(s.value) from score s join stage_result sr on s.stage_result_id = sr.id "
         "where sr.program_id = ? and sr.stage = 'full' group by s.name")
    return dict(c.execute(q, (pid,)).fetchall())


ev = sorted([r for r in rows if r[1] == "evaluated" and r[3] is not None], key=lambda r: -r[3])
for r in ev[:top]:
    s = scores(r[0])
    print(f"{r[0]} {r[2] or 'seed':6s} fit={r[3]:+.4f} " + " ".join(
        f"{k.replace('_vs_fixed_qaoa', '').replace('cx_depth_ratio', 'dratio')}={s.get(k, float('nan')):.3g}" for k in KEYS)
        + "  | " + (r[4] or "")[:110].replace("\n", " "))
