"""File-queue LLMClient: zioqevolve makes no model calls itself.

Each mutation request is written to queue/pending/<id>.json. An outside orchestrator starts a
Claude subagent (model taken from the request) that writes its answer to queue/done/<id>.txt.
The client then returns that text to zioqevolve as the "LLM response" (cost 0).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from evolver.llm import LLMError, LLMRequest, LLMResponse

ROLE_NOTES = {
    "explorer": (
        "\n\n# Your role in this search: EXPLORER\n"
        "You are one of the stronger models, used for exploration. Aim for a structurally new, well-motivated "
        "idea (new ansatz structure, new mixer or phase-separator construction, new schedule principle, "
        "Clifford+T-aware design...) rather than a small tweak. A full rewrite of one block is welcome even "
        "if the requested format is edits (a BLOCK rewrite is always accepted). Say in your explanation why "
        "the idea should work and how it differs from known QAOA variants."),
    "refiner": (
        "\n\n# Your role in this search: REFINER\n"
        "Make a focused, well-reasoned improvement to the current program: tune, simplify, fix a weakness "
        "shown by the scores, or transplant one good idea from an inspiration program. Plain re-tuning or "
        "snapping of the seed's p=3 angles is exhausted (see background) and will be a duplicate: change "
        "something structural or build on a structural idea from the inspirations."),
}


def role_for(model_id: str) -> str:
    return "refiner" if model_id == "sonnet" else "explorer"


class QueueClient:
    def __init__(self, queue_dir: Path, timeout_s: float = 3600.0, poll_s: float = 2.0):
        self.q = Path(queue_dir)
        for d in ("pending", "claimed", "done", "archive"):
            (self.q / d).mkdir(parents=True, exist_ok=True)
        self.timeout_s, self.poll_s = timeout_s, poll_s
        self._n = 0

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self._n += 1
        rid = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{self._n:05d}"
        role = role_for(request.model_id)
        payload = {"id": rid, "model": request.model_id, "role": role, "created": time.time(),
                   "system": request.system, "user": request.user + ROLE_NOTES[role]}
        tmp = self.q / "pending" / f"{rid}.json.tmp"
        tmp.write_text(json.dumps(payload))
        tmp.rename(self.q / "pending" / f"{rid}.json")
        t0 = time.monotonic()
        done = self.q / "done" / f"{rid}.txt"
        while True:
            if done.exists():
                text = done.read_text()
                for d in ("pending", "claimed"):
                    f = self.q / d / f"{rid}.json"
                    if f.exists():
                        f.rename(self.q / "archive" / f"{rid}.json")
                done.rename(self.q / "archive" / f"{rid}.txt")
                if not text.strip():
                    raise LLMError("subagent returned an empty answer", "other")
                return LLMResponse(text, 0, 0, 0, 0.0, time.monotonic() - t0)
            if time.monotonic() - t0 > self.timeout_s:
                for d in ("pending", "claimed"):
                    f = self.q / d / f"{rid}.json"
                    if f.exists():
                        f.rename(self.q / "archive" / f"{rid}.expired.json")
                raise LLMError("no subagent answer within the time limit", "other")
            await asyncio.sleep(self.poll_s)
