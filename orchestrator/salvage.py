"""Re-use orphaned subagent answers (their requester died in a restart) for new pending requests
with the same model and a parent program the answer applies to. Run before next.py."""
import json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evolver.proposal import apply_proposal  # noqa: E402
q = ROOT / "queue"
log = ROOT / "work" / "dispatched.txt"
done = set(log.read_text().split()) if log.exists() else set()
(q / "orphans").mkdir(exist_ok=True)
try:
    cur = (ROOT / "work" / "main.pid").read_text().strip()
except OSError:
    cur = ""
for f in sorted((q / "done").glob("*.txt")):
    rid = f.stem
    if rid.split("-")[1] == cur or time.time() - f.stat().st_mtime < 60:
        continue
    model = "unknown"
    for d in ("claimed", "archive", "pending"):
        j = q / d / f"{rid}.json"
        if j.exists():
            model = json.loads(j.read_text())["model"]
            break
    f.rename(q / "orphans" / f"{model}__{rid}.txt")
for ans in sorted((q / "orphans").glob("*__*.txt")):
    model = ans.name.split("__")[0]
    text = ans.read_text()
    for f in sorted((q / "pending").glob("*.json")):
        d = json.loads(f.read_text())
        if d["id"] in done or d["model"] != model:
            continue
        u = d["user"]
        parent = re.search(r"```python\n(.*?)\n```", u[u.index("# Current program"):], re.S).group(1) + "\n"
        try:
            apply_proposal(parent, text)
        except Exception:
            continue
        f.rename(q / "claimed" / f.name)
        tmp = q / "done" / f"{d['id']}.txt.tmp"
        tmp.write_text(text)
        tmp.rename(q / "done" / f"{d['id']}.txt")
        with log.open("a") as fh:
            fh.write(d["id"] + "\n")
        ans.rename(q / "orphans" / ("used_" + ans.name))
        with (ROOT / "work" / "orphan_reuse.log").open("a") as fh:
            fh.write(f"{time.strftime('%FT%TZ', time.gmtime())} {ans.name} -> {d['id']}\n")
        print("salvaged", ans.name, "->", d["id"])
        break
