"""Jev: a fast judgment model (TypeSafe System One). Give it facts and ask typed questions.

    from jev import jev
    a = jev.ask({"thumb_touch_N": 3.1, "index_touch_N": 2.2, "cube_rose_mm": 98, "hand_rose_mm": 100},
                {"held": ("noul", "Is the cube held in the hand?")})        # -> {"held": 0.97}
"""
from __future__ import annotations

import json
import os
import urllib.request

_URL = os.environ.get("JEV_PROXY", "http://127.0.0.1:18770")


class Jev:
    def ask(self, state: dict, questions: dict) -> dict:
        """questions: {id: ("noul", text) | ("choice", text, {option: description}) | ("score", text, [levels low->high])}.
        Returns {id: P(yes)} for noul, {id: [option, {option: p}]} for choice, {id: [0..1 position, confidence]} for score."""
        req = urllib.request.Request(_URL + "/ask", data=json.dumps({"state": state, "questions": {k: list(v) for k, v in questions.items()}}, default=float).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.load(r)
        except Exception as e:
            raise RuntimeError(f"Jev is not reachable: {e}")
        if "error" in out:
            raise RuntimeError("Jev: " + out["error"])
        return out["answers"]

    def yes(self, state: dict, question: str, threshold: float = 0.5) -> bool:
        """One yes/no judgment."""
        return self.ask(state, {"q": ("noul", question)})["q"] >= threshold


jev = Jev()
