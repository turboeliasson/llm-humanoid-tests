"""Local page: the live robot next to every prompt, code block, output and Jev answer.

    .venv/bin/python controller/dashboard.py   ->  http://127.0.0.1:8796
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
PAGE = (Path(__file__).parent / "dashboard.html").read_text


class H(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        p = self.path.split("?")[0].strip("/").split("/")
        try:
            if p == [""]:
                return self._send(PAGE().encode(), "text/html; charset=utf-8")
            if p == ["api", "system"]:
                # The prompt the latest run actually used (copied at its start), else the current file.
                rid = (RUNS / "LATEST").read_text().strip() if (RUNS / "LATEST").exists() else ""
                f = RUNS / rid / "system.md"
                f = f if rid and f.exists() else ROOT / "prompts" / "system.md"
                return self._send(f.read_bytes(), "text/plain; charset=utf-8")
            if p == ["api", "runs"]:
                out = []
                for d in sorted((d for d in RUNS.iterdir() if (d / "run.json").exists()), reverse=True):
                    r = json.loads((d / "run.json").read_text())
                    st = r.get("steps", [])
                    out.append({"id": r["id"], "label": r.get("label", ""), "model": r.get("model"), "status": r["status"],
                                "turns": len(st), "ai_s": round(sum(x.get("llm_wall_s") or 0 for x in st)),
                                "code_s": round(sum(x.get("exec_wall_s") or 0 for x in st)),
                                "sim_s": round(((st[-1].get("sim_time_after") or st[-1]["sim_time_before"])
                                                - st[0]["sim_time_before"]) if st else 0, 1),
                                "max_lift_m": r.get("max_lift_m"), "referee": r.get("referee"),
                                "jev_calls": sum(1 for x in st for e in x.get("events", []) if e["kind"] == "jev"),
                                "code_errors": sum(1 for x in st if "Traceback" in (x.get("output") or ""))})
                return self._send(json.dumps(out).encode(), "application/json")
            if p[:2] == ["api", "run"]:
                rid = p[2] if len(p) > 2 and p[2] != "latest" else (RUNS / "LATEST").read_text().strip()
                return self._send((RUNS / rid / "run.json").read_bytes(), "application/json")
            if p[:2] == ["api", "prompt"] and len(p) == 4:
                f = RUNS / p[2] / f"step-{int(p[3]):02d}" / "prompt.md"
                return self._send(f.read_bytes(), "text/plain; charset=utf-8")
        except (FileNotFoundError, ValueError):
            return self._send(b"{}", "application/json", 404)
        self._send(b"not found", "text/plain", 404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    print("dashboard on http://127.0.0.1:8796", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8796), H).serve_forever()
