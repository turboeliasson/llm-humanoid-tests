"""The robot's own interface: sensors, motor commands, camera. Nothing else.

    from robot_sdk import robot

One tick is 20 ms. The robot's clock runs only while robot.step() or robot.move_joints() runs.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import struct
from pathlib import Path

import numpy as np

_SOCK = os.environ.get("ROBOT_SOCK", "/run/robot/dev.sock")
_ATTACH = Path(os.environ.get("ROBOT_ATTACH", "./attach"))
_MAX_SHOW = 4


class RobotError(RuntimeError):
    pass


class Robot:
    DT = 0.02

    def __init__(self):
        self._s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._s.connect(_SOCK)
        info = self._call({"op": "info"})
        self.JOINTS = list(info["joints"])
        self.default_kp = dict(zip(self.JOINTS, info["kp"]))
        self.default_kd = dict(zip(self.JOINTS, info["kd"]))
        self.max_torque = dict(zip(self.JOINTS, info["tau_max"]))
        self.limits = {n: (lo, hi) for n, lo, hi in zip(self.JOINTS, info["lo"], info["hi"])}
        self.velocity_limits = info.get("velocity_limits", {})
        kin = Path(os.environ.get("ROBOT_MODEL", "/srv/ai/share/kinematics.json"))
        self.model = json.loads(kin.read_text()) if kin.exists() else {}
        self._pending = {}
        self._shown = 0
        self._q_cmd = None

    # ---- wire ----
    def _call(self, req):
        b = json.dumps(req, separators=(",", ":")).encode()
        self._s.sendall(struct.pack(">I", len(b)) + b)
        h = self._rx(4)
        out = json.loads(self._rx(struct.unpack(">I", h)[0]))
        if isinstance(out, dict) and out.get("error"):
            raise RobotError(out["error"])
        return out

    def _rx(self, n):
        buf = bytearray()
        while len(buf) < n:
            c = self._s.recv(min(1 << 20, n - len(buf)))
            if not c:
                raise RobotError("lost the connection to the robot")
            buf += c
        return bytes(buf)

    def _obs(self, o):
        o["joint_pos"] = dict(zip(self.JOINTS, o.pop("q")))
        o["joint_vel"] = dict(zip(self.JOINTS, o.pop("dq")))
        o["joint_torque"] = dict(zip(self.JOINTS, o.pop("tau")))
        return o

    # ---- sensors ----
    def observe(self) -> dict:
        """Read all sensors without advancing time."""
        return self._obs(self._call({"op": "obs"}))

    def camera(self) -> dict:
        """Head camera: {"rgb": HxWx3 uint8, "depth_m": HxW float32 (metres along the view axis), "time": s}."""
        r = self._call({"op": "camera"})
        return {"rgb": np.load(r["rgb"]), "depth_m": np.load(r["depth"]), "time": r["time"]}

    def show(self, image, name: str = "") -> str:
        """Attach an image (HxWx3 uint8 array or a PNG/JPEG file path) to this program's output so you can look at it.
        At most 4 images per program."""
        if self._shown >= _MAX_SHOW:
            return "not attached: at most 4 images per program"
        _ATTACH.mkdir(parents=True, exist_ok=True)
        self._shown += 1
        dst = _ATTACH / f"{self._shown}_{(name or 'image').replace('/', '_')[:40]}.png"
        if isinstance(image, (str, Path)):
            shutil.copy(str(image), dst)
        else:
            from PIL import Image
            Image.fromarray(np.asarray(image, np.uint8)).save(dst)
        return str(dst)

    # ---- motors ----
    def set_gains(self, kp: dict | None = None, kd: dict | None = None):
        """Change position gain kp (Nm/rad) and damping kd (Nm s/rad) for the named joints. Takes effect on the next step."""
        if kp:
            self._pending.setdefault("kp", {}).update({k: float(v) for k, v in kp.items()})
        if kd:
            self._pending.setdefault("kd", {}).update({k: float(v) for k, v in kd.items()})

    def command(self, q: dict | None = None, tau: dict | None = None):
        """Latch motor commands for the named joints: position target q (rad) and feed-forward torque tau (Nm).
        Each motor applies kp*(q - pos) - kd*vel + tau, limited to its max torque, 500 times a second.
        Commands stay latched until changed. Takes effect on the next step."""
        if q:
            self._pending.setdefault("q", {}).update({k: float(v) for k, v in q.items()})
        if tau:
            self._pending.setdefault("tau", {}).update({k: float(v) for k, v in tau.items()})

    def step(self, n: int = 1) -> dict:
        """Let n ticks (20 ms each) pass with the latched commands, then return the sensors."""
        req = {"op": "step", "n": int(n)}
        req.update(self._pending)
        if "q" in self._pending and self._q_cmd is not None:
            self._q_cmd.update(self._pending["q"])
        self._pending = {}
        return self._obs(self._call(req))

    def move_joints(self, targets: dict, duration: float) -> dict:
        """Move the named joints to absolute targets (rad) along one smooth path over `duration` seconds, then return
        the sensors. Joints you leave out keep their latched targets. It only interpolates position targets."""
        if self._q_cmd is None:
            self._q_cmd = dict(self.observe()["joint_pos"])
        start = {k: self._q_cmd.get(k) for k in targets}
        n = max(1, int(round(duration / self.DT)))
        o = None
        for i in range(1, n + 1):
            s = i / n
            s = s * s * s * (10 - 15 * s + 6 * s * s)
            self.command(q={k: start[k] + s * (float(v) - start[k]) for k, v in targets.items()})
            o = self.step(1)
        return o

    def locomotion(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0):
        """Built-in walking: a trained leg controller that keeps the robot balanced and follows a velocity command in
        the robot's own heading frame (vx forward m/s, vy left m/s, wz turn rate rad/s, counter-clockwise). All zeros =
        stand still and keep balance. While on, it owns the 12 leg motors; your commands to waist, head, arms and fingers
        still apply. Takes effect on the next step. A robot without a walking controller refuses that step: RobotError."""
        self._pending["loco"] = True
        self._pending["vel"] = [float(vx), float(vy), float(wz)]

    def locomotion_off(self):
        """Hand the leg motors back to your own commands (the robot will fall unless you balance it yourself)."""
        self._pending["loco"] = False

    def reset(self) -> dict:
        """Ask the operator to stand the robot back up at the start position and put the scene back. Counted against you."""
        self._pending, self._q_cmd = {}, None
        return self._obs(self._call({"op": "reset"}))


robot = Robot()
