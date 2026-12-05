"""Minimal MCP server (stdio, newline-delimited JSON-RPC) exposing run_robot_code. Started by Claude Code with RUN_DIR set."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from core import TOOL_DESCRIPTION, run_robot_code  # noqa: E402

RUN_DIR = Path(os.environ["RUN_DIR"])
TOOL = {
    "name": "run_robot_code",
    "description": TOOL_DESCRIPTION,
    "inputSchema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "The Python program to run."},
            "note": {"type": "string", "description": "One sentence: what this code does and why."},
        },
        "required": ["code"],
    },
}


def reply(msg_id, result=None, error=None):
    out = {"jsonrpc": "2.0", "id": msg_id}
    out["error" if error else "result"] = error or result
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        continue
    if method == "initialize":
        reply(mid, {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {}}, "serverInfo": {"name": "robot", "version": "1.0"}})
    elif method == "tools/list":
        reply(mid, {"tools": [TOOL]})
    elif method == "tools/call":
        args = msg.get("params", {}).get("arguments", {})
        try:
            text, images = run_robot_code(RUN_DIR, args.get("code", ""), args.get("note", ""))
            content = [{"type": "text", "text": text}]
            for im in images:
                content.append({"type": "image", "data": im["png_b64"], "mimeType": "image/png"})
            reply(mid, {"content": content, "isError": False})
        except Exception as exc:
            reply(mid, {"content": [{"type": "text", "text": f"harness error: {exc}"}], "isError": True})
    elif method == "ping":
        reply(mid, {})
    else:
        reply(mid, error={"code": -32601, "message": f"method not found: {method}"})
