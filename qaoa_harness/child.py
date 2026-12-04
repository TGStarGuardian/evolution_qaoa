"""Child-process side: loads an evolved program and answers the parent's requests.

The child never sees the graph. It only receives local, label-free contexts
(edge weight, endpoint degrees, triangle counts; node degree...) and global summary
statistics. Its only window on the instance is the budgeted, shot-noisy oracle.
"""
from __future__ import annotations

import importlib.util
import resource
import sys
import traceback

import numpy as np


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def main(conn, program_path: str, mem_mb: int):
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
    except Exception:
        pass
    try:
        spec = importlib.util.spec_from_file_location("evolved_program", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except BaseException:
        conn.send(("error", "import failed:\n" + traceback.format_exc(limit=4)))
        return
    conn.send(("ready", None))

    def serve_call(msg):
        _, fname, args = msg
        try:
            fn = getattr(mod, fname)
            res = fn(*args)
            if fname == "structure":
                res = dict(res)
            elif res is None:
                res = []
            else:
                res = [tuple(float(x) if isinstance(x, (float, np.floating)) else
                             int(x) if isinstance(x, (int, np.integer)) else x for x in g) for g in res]
            conn.send(("ok", res))
        except BaseException:
            conn.send(("error", f"{fname} raised:\n" + traceback.format_exc(limit=4)))

    def oracle(theta):
        theta = np.asarray(theta, dtype=float).ravel().tolist()
        conn.send(("oracle", theta))
        while True:
            m = conn.recv()
            if m[0] == "call":
                serve_call(m)
            elif m[0] == "oracle_result":
                if m[1] is None:
                    raise RuntimeError(m[2])
                return m[1]
            else:
                raise RuntimeError(f"unexpected message {m[0]}")

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg[0] == "call":
            serve_call(msg)
        elif msg[0] == "schedule":
            t0 = _cpu()
            try:
                theta = mod.schedule(dict(msg[1]), oracle)
                theta = np.asarray(theta, dtype=float).ravel().tolist()
                conn.send(("theta", theta))
            except BaseException:
                conn.send(("error", "schedule raised:\n" + traceback.format_exc(limit=4)))
        elif msg[0] == "cpu":
            conn.send(("cpu", _cpu()))
        elif msg[0] == "quit":
            return


if __name__ == "__main__":
    sys.exit("run via the evaluator")
