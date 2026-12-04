"""Pre-submission check for mutation subagents.

  python3 orchestrator/check_answer.py REQUEST_ID ANSWER_FILE

Applies the answer to the parent program in the request (exactly as zioqevolve will) and runs the
fast smoke stage (n = 8, one graph). Prints OK plus the smoke scores, or the error to fix.
This is only a sanity check; the real score comes from the full evaluation.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def parent_source(user: str) -> str:
    i = user.index("# Current program")
    m = re.search(r"```python\n(.*?)\n```", user[i:], re.S)
    return m.group(1) + "\n"


def main():
    from evolver.proposal import ProposalError, apply_proposal
    from qaoa_harness import evaluate as E
    rid, ans = sys.argv[1], sys.argv[2]
    req = None
    for d in ("claimed", "pending"):
        f = ROOT / "queue" / d / f"{rid}.json"
        if f.exists():
            req = json.loads(f.read_text())
    if req is None:
        sys.exit(f"request {rid} not found in queue/claimed or queue/pending")
    try:
        src = apply_proposal(parent_source(req["user"]), Path(ans).read_text()).source
    except ProposalError as e:
        print("PROPOSAL FORMAT ERROR:", e)
        sys.exit(1)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    try:
        rows, dt = E.evaluate(f.name, "smoke", "check", rid)
        sc, viol, fb = E.summarize(rows, "smoke")
    except Exception as e:  # noqa: BLE001
        print("PROGRAM ERROR:", e)
        sys.exit(1)
    if viol:
        print("HARD LIMIT VIOLATED (n=8 smoke):", "; ".join(viol))
        print(fb)
        sys.exit(1)
    print("OK (n=8 smoke, 1 graph; not the real score):", fb)


if __name__ == "__main__":
    main()
