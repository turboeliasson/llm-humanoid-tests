"""Forward and inverse kinematics for the H2 Plus + SHARPA Wave (plain numpy, no simulator).

The kinematic model (joint frames, axes, limits) is the robot description exported once from
the loaded asset (``model/h2plus_kinematics.json``), the same static data a real controller
loads from the manufacturer. It contains geometry only: no masses, contacts, physics or time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL = Path(__file__).parent / "model" / "h2plus_kinematics.json"


def _quat_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _T(xform) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _quat_to_R(xform[3:7])
    T[:3, 3] = xform[:3]
    return T


def _axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(4)
    R[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return R


class Kinematics:
    def __init__(self, model: Path = MODEL):
        data = json.loads(Path(model).read_text())
        self.by_child = {j["child"]: j for j in data["joints"]}
        self.limits = {j["name"]: tuple(j["limits"]) for j in data["joints"] if j["type"] == "REVOLUTE"}

    def set_base(self, pose_xyzw) -> None:
        """Use the robot's current base pose (pelvis position + quaternion xyzw), e.g. after walking."""
        self.by_child["pelvis"]["X_p"] = [float(v) for v in pose_xyzw]

    def chain(self, link: str) -> list[dict]:
        out = []
        while link in self.by_child:
            j = self.by_child[link]
            out.append(j)
            link = j["parent"]
        return out[::-1]

    def chain_joints(self, link: str) -> list[str]:
        return [j["name"] for j in self.chain(link) if j["type"] == "REVOLUTE"]

    def fk(self, q: dict[str, float], link: str, offset=(0.0, 0.0, 0.0)) -> np.ndarray:
        """World 4x4 pose of ``link``; ``offset`` is a point in the link frame."""
        T = np.eye(4)
        for j in self.chain(link):
            T = T @ _T(j["X_p"])
            if j["type"] == "REVOLUTE":
                T = T @ _axis_angle(j["axis"], q.get(j["name"], 0.0))
            T = T @ np.linalg.inv(_T(j["X_c"]))
        if any(offset):
            o = np.eye(4)
            o[:3, 3] = offset
            T = T @ o
        return T

    def position(self, q: dict[str, float], link: str, offset=(0.0, 0.0, 0.0)) -> np.ndarray:
        return self.fk(q, link, offset)[:3, 3]

    def ik_position(self, q0: dict[str, float], link: str, target, joints: list[str], offset=(0.0, 0.0, 0.0),
                    iters: int = 300, damping: float = 0.03, tol: float = 0.002, margin: float = 0.03,
                    posture_weight: float = 0.01) -> tuple[dict[str, float], float]:
        """Damped least-squares position IK over ``joints``. Returns (joint targets, error in metres)."""
        target = np.asarray(target, float)
        q = dict(q0)
        for _ in range(iters):
            p = self.position(q, link, offset)
            err = target - p
            if np.linalg.norm(err) < tol:
                break
            J = np.zeros((3, len(joints)))
            for k, name in enumerate(joints):
                dq = dict(q)
                dq[name] += 1e-4
                J[:, k] = (self.position(dq, link, offset) - p) / 1e-4
            step = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), err)
            step += posture_weight * np.array([q0[n] - q[n] for n in joints])
            for k, name in enumerate(joints):
                lo, hi = self.limits[name]
                q[name] = float(np.clip(q[name] + np.clip(step[k], -0.15, 0.15), lo + margin, hi - margin))
        return {n: q[n] for n in joints}, float(np.linalg.norm(target - self.position(q, link, offset)))
