"""Operator client for the robot server (root only).  python plant/opclient.py NAME '{"op":"truth"}'"""
from __future__ import annotations

import json
import os
import socket
import struct
import sys


def op(name, req, sock=None):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock or os.path.join(os.environ.get("ROBOT_RUN_DIR", "/run/robot"), f"{name}.op.sock"))
    b = json.dumps(req).encode()
    s.sendall(struct.pack(">I", len(b)) + b)
    h = b""
    while len(h) < 4:
        c = s.recv(4 - len(h))
        if not c:
            s.close()
            return {"closed": True}
        h += c
    n = struct.unpack(">I", h)[0]
    buf = bytearray()
    while len(buf) < n:
        c = s.recv(min(1 << 20, n - len(buf)))
        if not c:
            break
        buf += c
    s.close()
    return json.loads(buf)


if __name__ == "__main__":
    print(json.dumps(op(sys.argv[1], json.loads(sys.argv[2]))))
