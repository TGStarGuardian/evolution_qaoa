"""Start or resume a zioqevolve run whose mutations come from the file queue.

  python3 orchestrator/run.py new  [--runs-dir runs] [--max-evals N]
  python3 orchestrator/run.py resume RUN_DIR [--max-evals N]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

from evolver.config import load_config  # noqa: E402
from evolver.controller import Controller  # noqa: E402
from orchestrator.bridge import QueueClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["new", "resume"])
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--queue", default=str(ROOT / "queue"))
    ap.add_argument("--max-evals", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    client = QueueClient(Path(a.queue))
    ov = {"max_evaluations": a.max_evals} if a.max_evals else None
    if a.cmd == "new":
        cfg = load_config(ROOT / "problem")
        ctl = Controller.create(cfg, Path(a.runs_dir), client, ov)
        print(ctl.run_dir, flush=True)
    else:
        ctl = Controller.resume(Path(a.run_dir), client, ov, force=a.force)
    status = asyncio.run(ctl.run())
    ctl.store.close()
    print("finished:", status, flush=True)


if __name__ == "__main__":
    main()
