"""Print pending requests not yet dispatched (id model), and mark them dispatched.
usage: python3 orchestrator/next.py [MAX]"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
q = ROOT / "queue"
log = ROOT / "work" / "dispatched.txt"
done = set(log.read_text().split()) if log.exists() else set()
inflight = sum(1 for d in ("pending", "claimed") for f in (q / d).glob("*.json")
               if f.stem in done)
if len(sys.argv) > 1 and sys.argv[1] == "auto":
    mx = max(0, int(sys.argv[2] if len(sys.argv) > 2 else 8) - inflight)
else:
    mx = int(sys.argv[1]) if len(sys.argv) > 1 else 99
out = []
for f in sorted((q / "pending").glob("*.json")):
    d = json.loads(f.read_text())
    if d["id"] in done:
        continue
    out.append((d["id"], d["model"]))
    if len(out) >= mx:
        break
with log.open("a") as fh:
    for rid, _ in out:
        fh.write(rid + "\n")
for rid, m in out:
    print(rid, m)
# stale: dispatched but still pending after 40 min -> redispatch hint
now = time.time()
for f in sorted((q / "pending").glob("*.json")):
    d = json.loads(f.read_text())
    if d["id"] in done and now - d["created"] > 2400:
        print("STALE", d["id"], d["model"])
