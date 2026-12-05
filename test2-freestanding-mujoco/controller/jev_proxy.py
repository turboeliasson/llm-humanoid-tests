"""Local Jev proxy: the robot machine asks Jev through an SSH reverse tunnel, so the TypeSafe key never leaves this Mac.

    .venv/bin/python controller/jev_proxy.py     (listens on 127.0.0.1:18770)
POST /ask {"state": {...}, "questions": {id: ["noul", text] | ["choice", text, {opt: desc}] | ["score", text, [levels]]}}
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

KEY = os.environ.get("TYPESAFE_API_KEY") or subprocess.check_output(
    ["security", "find-generic-password", "-s", "typesafe-api-key", "-a", "default", "-w"], text=True).strip()
CLIENT = TypeSafeClient(api_key=KEY)
LOG = Path(__file__).resolve().parent.parent / "runs" / "jev_log.jsonl"


def ask(state, questions):
    qs = {}
    for qid, spec in questions.items():
        kind = spec[0]
        if kind == "noul":
            qs[qid] = Noul(instructions=spec[1])
        elif kind == "choice":
            qs[qid] = Choice(instructions=spec[1], criteria=spec[2])
        elif kind == "score":
            qs[qid] = Score(instructions=spec[1], criteria=spec[2])
        else:
            raise ValueError(f"unknown question kind {kind}")
    resp = CLIENT.system_one(state=state, questions=qs)
    out = {}
    for qid, spec in questions.items():
        if spec[0] == "noul":
            out[qid] = round(float(resp.nouls[qid].noul), 3)
        elif spec[0] == "choice":
            c = resp.choices[qid]
            out[qid] = [c.choice, {k: round(float(v), 3) for k, v in c.probabilities.items()}]
        else:
            s = resp.scores[qid]
            out[qid] = [round(float(s.score), 3), round(float(s.confidence), 3)]
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        t0 = time.time()
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            out = {"answers": ask(body["state"], body["questions"])}
            code = 200
        except Exception as e:
            out, code = {"error": f"{type(e).__name__}: {e}"}, 500
        out["wall_s"] = round(time.time() - t0, 3)
        with LOG.open("a") as f:
            f.write(json.dumps({"t": time.time(), "req": body if code == 200 else None, "out": out}) + "\n")
        b = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 18770), H).serve_forever()
