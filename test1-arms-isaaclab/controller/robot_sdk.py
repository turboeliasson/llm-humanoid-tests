"""The only interface the AI's code gets: the robot, its kinematic model, and Jev.

Code written by the AI imports this module and nothing else robot-related:

    from robot_sdk import robot, kin, jev, ARM_JOINTS, HAND_JOINTS, PALM_POINT, log

Every robot command and every Jev question is appended to the step's event log, which
the dashboard shows next to the code.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from kin import Kinematics

API = os.environ.get("ROBOT_API", "http://127.0.0.1:18765")
EVENTS = Path(os.environ.get("STEP_EVENTS", "/tmp/h2-step-events.jsonl"))

ARM_JOINTS = {
    side: [f"{side}_shoulder_pitch_joint", f"{side}_shoulder_roll_joint", f"{side}_shoulder_yaw_joint",
           f"{side}_elbow_joint", f"{side}_wrist_roll_joint", f"{side}_wrist_pitch_joint", f"{side}_wrist_yaw_joint"]
    for side in ("left", "right")
}
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_JOINTS = {
    side: {
        "thumb": [f"{side}_thumb_CMC_FE", f"{side}_thumb_CMC_AA", f"{side}_thumb_MCP_FE", f"{side}_thumb_MCP_AA",
                  f"{side}_thumb_IP"],
        "index": [f"{side}_index_MCP_FE", f"{side}_index_MCP_AA", f"{side}_index_PIP", f"{side}_index_DIP"],
        "middle": [f"{side}_middle_MCP_FE", f"{side}_middle_MCP_AA", f"{side}_middle_PIP", f"{side}_middle_DIP"],
        "ring": [f"{side}_ring_MCP_FE", f"{side}_ring_MCP_AA", f"{side}_ring_PIP", f"{side}_ring_DIP"],
        "pinky": [f"{side}_pinky_CMC", f"{side}_pinky_MCP_FE", f"{side}_pinky_MCP_AA", f"{side}_pinky_PIP",
                  f"{side}_pinky_DIP"],
    }
    for side in ("left", "right")
}
# Thumb-index pinch point in the hand_C_MC frame, measured by NVIDIA for this hand.
PALM_POINT = {
    "left": (0.08611124818088065, -0.005675509582575613, 0.11567062942496234),
    "right": (0.08611175437468235, 0.006718550527126339, 0.1156889716558436),
}


def _sync_base(obs: dict) -> dict:
    """Keep the kinematic model's base where the robot actually stands."""
    if isinstance(obs, dict) and obs.get("base_pose_xyzw"):
        kin.set_base(obs["base_pose_xyzw"])
    return obs


def log(kind: str, **data) -> None:
    with EVENTS.open("a") as f:
        f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, default=float) + "\n")


def _http(path: str, payload: dict | None = None, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return json.load(e)


class Robot:
    """The H2 Plus. Physics only moves when you call move_joints; nothing can be undone."""

    def observe(self) -> dict:
        """Joint encoders, link positions from forward kinematics, perceived objects (noisy vision)."""
        return _sync_base(_http("/obs"))

    def walk_to(self, x: float, y: float, yaw: float | None = None, duration: float = 3.0) -> dict:
        """Walk the robot's base to (x, y) with heading ``yaw`` (radians; 0 faces +x, pi/2 faces +y).

        Stands in for the H2's walking controller: you choose where to stand, the legs are not simulated.
        The arms and fingers hold their targets while walking. Returns the observation afterwards.
        """
        payload = {"x": float(x), "y": float(y), "duration": float(duration)}
        if yaw is not None:
            payload["yaw"] = float(yaw)
        t0 = time.time()
        obs = _http("/walk", payload)
        log("walk_to", x=x, y=y, yaw=yaw, duration=duration, wall_s=round(time.time() - t0, 2), error=obs.get("error"))
        if "error" in obs:
            raise RuntimeError(obs["error"])
        return _sync_base(obs)

    def move_joints(self, targets: dict[str, float], duration: float = 1.0, intent: str = "", expect: str = "",
                    watch: bool = True) -> dict:
        """Smoothly move the named joints to absolute targets (radians) over ``duration`` seconds.

        Joints not named keep their current targets. Returns the observation after the move.

        With ``watch=True`` (default) the move runs in 0.2 s slices and Jev checks the robot after
        each slice. Say what the move is for in ``intent`` and what should and should not happen in
        ``expect`` (for example "the cube stays still; fingers do not touch it"). If Jev judges that
        something unexpected has happened, the robot stops where it is and the returned observation
        has ``obs["watchdog"] = {"stopped": True, "reason_state": ..., "p_stop": ...}``.
        """
        clean = {k: float(v) for k, v in targets.items()}
        t0 = time.time()
        if not watch or duration < 0.3:
            obs = _http("/act", {"targets": clean, "duration": float(duration)})
            log("move_joints", n_joints=len(clean), duration=duration, wall_s=round(time.time() - t0, 2),
                error=obs.get("error"), sim_time=obs.get("sim_time"),
                cube=obs.get("perceived_objects", {}).get("orange_cube", {}).get("position"))
            if "error" in obs:
                raise RuntimeError(obs["error"])
            return _sync_base(obs)
        before = self.observe()
        cube0 = _cube_avg(before)
        n = max(2, round(duration / 0.2))
        mid = f"m{time.time_ns()}"
        obs, stop = before, None
        for i in range(n):
            obs = _http("/act", {"targets": clean, "duration": float(duration),
                                 "segment": {"id": mid, "from": i / n, "to": (i + 1) / n}})
            if "error" in obs:
                raise RuntimeError(obs["error"])
            if i == n - 1:
                break
            state = watch_state(before, obs, intent, expect, (i + 1) / n, cube0, _cube_avg(obs))
            p = jev.stop_check(state)
            if p > 0.6:
                stop = {"stopped": True, "at_progress": round((i + 1) / n, 2), "p_stop": p, "reason_state": state}
                break
        obs["watchdog"] = stop or {"stopped": False, "checks": n - 1}
        log("move_joints", n_joints=len(clean), duration=duration, wall_s=round(time.time() - t0, 2),
            sim_time=obs.get("sim_time"), cube=obs.get("perceived_objects", {}).get("orange_cube", {}).get("position"),
            intent=intent, watchdog=obs["watchdog"])
        _sync_base(obs)
        if stop:
            print(f"[watchdog] Jev stopped the move at {round(100 * stop['at_progress'])}% "
                  f"(p_stop={p}): {json.dumps(state)}", flush=True)
        return obs


TABLE_TOP_Z, TABLE_X, TABLE_Y = 1.035, (-0.20, 0.28), (-0.42, 0.42)


def _cube_avg(obs: dict, extra: int = 0) -> np.ndarray:
    """Average the cube position over several vision readings (physics does not move between them)."""
    if "orange_cube" not in obs["perceived_objects"]:
        return None
    pts = [obs["perceived_objects"]["orange_cube"]["position"]]
    pts += [_http("/obs")["perceived_objects"]["orange_cube"]["position"] for _ in range(extra)]
    return np.mean(np.array(pts), axis=0)


def watch_state(before: dict, now: dict, intent: str, expect: str, progress: float,
                c0: np.ndarray, c1: np.ndarray) -> dict:
    """What Jev sees between slices: named, unit-bearing facts about the move so far."""
    if c0 is None:  # bed scene: watch the cloth landmarks instead of a cube
        l0, l1 = before["perceived_objects"]["bedding_landmarks"], now["perceived_objects"]["bedding_landmarks"]
        moved = {k: float(np.linalg.norm(np.array(l1[k]) - np.array(l0[k]))) for k in l0}
        cover = max(v for k, v in moved.items() if k.startswith("cover"))
        duvet = max(v for k, v in moved.items() if k.startswith("duvet"))
        tips = [np.array(now["bodies"][f"right_{f}_DP"]) for f in FINGERS] + \
               [np.array(now["bodies"][f"left_{f}_DP"]) for f in FINGERS]
        return {"intent": intent or "(not given)", "expected": expect or "(not given)",
                "move_progress_percent": round(100 * progress),
                "hand_moved_mm": round(float(np.linalg.norm(hand_point(now, "right") - hand_point(before, "right"))) * 1000),
                "largest_cover_point_move_mm": round(cover * 1000), "largest_duvet_point_move_mm": round(duvet * 1000),
                "lowest_fingertip_height_m": round(float(min(t[2] for t in tips)), 3),
                "arm_tracking_error_deg": round(float(now.get("arm_tracking_error_max_rad", 0.0)) * 57.3, 1),
                "vision_noise_note": "cloth points are noisy by about 3 mm; moves under about 10 mm are noise"}
    hp0, hp1 = hand_point(before, "right"), hand_point(now, "right")
    tips = [np.array(now["bodies"][f"right_{f}_DP"]) for f in FINGERS]
    over = [t for t in tips if TABLE_X[0] <= t[0] <= TABLE_X[1] and TABLE_Y[0] <= t[1] <= TABLE_Y[1]]
    return {
        "intent": intent or "(not given)",
        "expected": expect or "(not given)",
        "move_progress_percent": round(100 * progress),
        "hand_moved_mm": round(float(np.linalg.norm(hp1 - hp0)) * 1000),
        "cube_moved_horizontally_mm": round(float(np.linalg.norm((c1 - c0)[:2])) * 1000),
        "cube_moved_vertically_mm": round(float((c1 - c0)[2]) * 1000),
        "cube_bottom_above_table_mm": round(float(c1[2] - 0.025 - TABLE_TOP_Z) * 1000),
        "pinch_point_to_cube_center_mm": round(float(np.linalg.norm(hp1 - c1)) * 1000),
        "lowest_fingertip_above_table_mm": round(float(min(t[2] for t in over) - TABLE_TOP_Z) * 1000) if over else None,
        "arm_tracking_error_deg": round(float(now.get("arm_tracking_error_max_rad", 0.0)) * 57.3, 1),
        "vision_noise_note": "cube positions from vision are noisy by about 2 mm per axis; changes under about 6 mm are noise",
    }


class Jev:
    """Fast typed judgments (TypeSafe System One). Use it for decisions code can't make by rule."""

    def __init__(self):
        self._client = None

    def _c(self):
        if self._client is None:
            from typesafe_sdk import TypeSafeClient  # noqa: PLC0415

            key = os.environ.get("TYPESAFE_API_KEY") or subprocess.check_output(
                ["security", "find-generic-password", "-s", "typesafe-api-key", "-a", "default", "-w"],
                text=True).strip()
            self._client = TypeSafeClient(api_key=key)
        return self._client

    def ask(self, state: dict, questions: dict) -> dict:
        """Ask several independent questions over one state.

        questions: {id: ("noul", instructions) | ("choice", instructions, {option: description})
                        | ("score", instructions, [level descriptions low->high])}
        Returns {id: value}: noul -> P(yes), choice -> (option, {option: p}), score -> (0..1 position, confidence).
        """
        from typesafe_sdk import Choice, Noul, Score  # noqa: PLC0415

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
        t0 = time.time()
        resp = self._c().system_one(state=state, questions=qs)
        out = {}
        for qid, spec in questions.items():
            if spec[0] == "noul":
                out[qid] = round(float(resp.nouls[qid].noul), 3)
            elif spec[0] == "choice":
                c = resp.choices[qid]
                out[qid] = (c.choice, {k: round(float(v), 3) for k, v in c.probabilities.items()})
            else:
                s = resp.scores[qid]
                out[qid] = (round(float(s.score), 3), round(float(s.confidence), 3))
        log("jev", state=state, questions={k: list(v) for k, v in questions.items()}, answers=out,
            wall_s=round(time.time() - t0, 3))
        return out


STOP_QUESTION = (
    "The robot is in the middle of a motion. Given its intent and what was expected, has something "
    "changed that means it should stop now so the planner can re-think? Stop for: the cube moving when it "
    "was expected to stay still; the cube slipping or falling when it was expected to move with the hand; "
    "a fingertip reaching the table surface (0 mm or below) when it should not; the arm lagging far behind its "
    "command (more than about 10 degrees). Do not stop for normal progress toward the goal or for changes small "
    "enough to be vision noise.")


def _stop_check(self, state: dict) -> float:
    from typesafe_sdk import Noul  # noqa: PLC0415

    t0 = time.time()
    resp = self._c().system_one(state=state, questions={"stop": Noul(instructions=STOP_QUESTION)})
    p = round(float(resp.nouls["stop"].noul), 3)
    log("watchdog", state=state, p_stop=p, wall_s=round(time.time() - t0, 3))
    return p


Jev.stop_check = _stop_check
robot = Robot()
kin = Kinematics()
jev = Jev()


# Right hand geometry from the SHARPA Wave meshes (validated: NVIDIA's pinch pose puts the thumb and index
# pads 1.9 mm apart, their midpoint 0.5 mm from NVIDIA's measured pinch point).
# Fingertip pad centres in each *_DP link frame: the finger runs along +x, the pad faces +y.
PAD_POINT = {"thumb": (0.020, 0.0078, 0.0), "index": (0.017, 0.0069, 0.0), "middle": (0.017, 0.0069, 0.0),
             "ring": (0.017, 0.0069, 0.0), "pinky": (0.017, 0.0069, 0.0)}
# Palm in the right_hand_C_MC frame: the palm surface faces +x, fingers point +z, +y runs across the palm.
PALM_CENTER = (0.025, 0.010, 0.045)


def finger_pads(obs: dict, side: str = "right") -> dict:
    """World position of every fingertip pad centre, {finger: np.array([x, y, z])}. Right hand only."""
    assert side == "right", "pad geometry is defined for the right hand"
    return {f: kin.position(obs["joint_pos"], f"right_{f}_DP", PAD_POINT[f]) for f in FINGERS}


def pad_normal(obs: dict, finger: str, side: str = "right") -> np.ndarray:
    """World direction the pad of ``finger`` faces (unit vector)."""
    return kin.fk(obs["joint_pos"], f"right_{finger}_DP")[:3, 1]


def palm_frame(obs: dict, side: str = "right") -> dict:
    """Palm centre on its surface plus unit directions: ``normal`` (the way the palm faces), ``fingers``
    (toward the fingertips) and ``across`` (index side to pinky side is -``across``). Right hand only."""
    assert side == "right", "palm geometry is defined for the right hand"
    T = kin.fk(obs["joint_pos"], "right_hand_C_MC")
    center = (T @ np.array([*PALM_CENTER, 1.0]))[:3]
    return {"center": center, "normal": T[:3, 0], "fingers": T[:3, 2], "across": T[:3, 1]}


def hand_point(obs: dict, side: str) -> np.ndarray:
    """World position of the thumb-index pinch point of one hand."""
    return kin.position(obs["joint_pos"], f"{side}_hand_C_MC", PALM_POINT[side])
