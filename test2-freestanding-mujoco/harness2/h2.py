"""Harness v2 for the H2 Plus + Sharpa Wave: three layers under the planner.

  reflex (50 Hz, trained)   the robot's built-in locomotion keeps balance and follows a velocity command, like the remote
  servo  (50 Hz, code)      hands hold world-frame targets while the body sways; smooth moves; finger closing on touch
  Jev    (2.5 Hz, judgment) watches every skill and stops it when things go wrong; verifies outcomes; picks options
  planner (the LLM)         chooses and sequences skills, reads the pictures, decides what to do after a failure

    from h2 import body, hand, eyes, kin, jev

State is kept between programs in ./.h2_state.pkl.
"""
from __future__ import annotations

import atexit
import math
import os
import pickle
from pathlib import Path

import mujoco
import numpy as np

from robot_sdk import robot

DT = 0.02
OMEGA = 3.13          # sqrt(g / centre-of-mass height)
CREEP = 0.05          # extra forward travel per two-step cycle (measured)
M = mujoco.MjModel.from_binary_path(os.environ.get("ROBOT_KIN_MODEL", "/srv/ai/share/robot_only.mjb"))
M.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_JOINTS = {
    "thumb": ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"),
    "index": ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"),
    "middle": ("middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP"),
    "ring": ("ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP"),
    "pinky": ("pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"),
}
# Stiff legs: the ankles must be stiffer than gravity's pull on an inverted pendulum (m*g*h = 740 Nm/rad).
LEG_GAINS = {"hip_pitch": (1500, 40), "hip_roll": (1500, 40), "hip_yaw": (800, 20), "knee": (1500, 40),
             "ankle_pitch": (1500, 200), "ankle_roll": (100, 10)}   # the roll ankle is torque-driven by the balance law
STATE_FILE = Path(".h2_state.pkl")


def leg_joints(side):
    return [f"{side}_{j}_joint" for j in LEG]


def arm_joints(side):
    return [f"{side}_{j}_joint" for j in ARM]


def finger_joints(side, fingers=FINGERS):
    return [f"{side[0]}h_{side}_{j}" for f in fingers for j in FINGER_JOINTS[f]]


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def yaw_R(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_err(Rc, Rt):
    return 0.5 * (np.cross(Rc[:, 0], Rt[:, 0]) + np.cross(Rc[:, 1], Rt[:, 1]) + np.cross(Rc[:, 2], Rt[:, 2]))


class Kin:
    """The robot's picture of itself: joint encoders + IMU orientation + the foot it stands on."""

    def __init__(self):
        self.m = M
        self.d = mujoco.MjData(M)       # where the robot is (estimated)
        self.s = mujoco.MjData(M)       # scratch copy for planning
        self.qadr, self.dadr, self.jid = {}, {}, {}
        for j in range(M.njnt):
            if M.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                n = M.joint(j).name
                self.qadr[n], self.dadr[n], self.jid[n] = int(M.jnt_qposadr[j]), int(M.jnt_dofadr[j]), j
        self.pelvis = M.body("pelvis").id
        self.sole = {s: M.site(f"{s}_sole").id for s in SIDES}
        self.xy = None
        self.mass = float(M.body_subtreemass[self.pelvis])

    def update(self, obs, reset_xy=False):
        d = self.d
        for n, v in obs["joint_pos"].items():
            d.qpos[self.qadr[n]] = v
        d.qpos[3:7] = obs["imu"]["quat_wxyz"]
        d.qpos[0:3] = 0.0
        mujoco.mj_kinematics(M, d)
        low = min(d.site_xpos[self.sole[s]][2] for s in SIDES)
        odo = np.array([obs["odometry"]["x"], obs["odometry"]["y"]])
        if self.xy is None or reset_xy or np.linalg.norm(odo - self.xy) > 0.05:
            self.xy = odo
        else:
            self.xy = self.xy + 0.2 * (odo - self.xy)      # the odometry reading is noisy (about 5 mm): smooth it
        d.qpos[0:2] = self.xy
        d.qpos[2] = -low
        d.qvel[:] = 0.0
        mujoco.mj_forward(M, d)

    # --- queries on the estimated state (or on the scratch state with data=kin.s) ---
    def com(self, data=None):
        return (data or self.d).subtree_com[self.pelvis].copy()

    def point(self, name, data=None):
        return (data or self.d).site_xpos[M.site(name).id].copy()

    def frame(self, name, data=None):
        return (data or self.d).site_xmat[M.site(name).id].reshape(3, 3).copy()

    def pelvis_pose(self, data=None):
        d = data or self.d
        return d.xpos[self.pelvis].copy(), d.xmat[self.pelvis].reshape(3, 3).copy()

    def camera_pose(self, data=None):
        d = data or self.d
        c = M.camera("head_cam").id
        return d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy()

    def gravity_torque(self, names):
        return {n: float(self.d.qfrc_bias[self.dadr[n]]) for n in names}

    def limits(self, n):
        return tuple(M.jnt_range[self.jid[n]])

    def scratch_from(self, targets):
        """Scratch state = estimated base pose with all joints at their commanded targets."""
        s = self.s
        s.qpos[:] = self.d.qpos
        for n, v in targets.items():
            s.qpos[self.qadr[n]] = v
        mujoco.mj_kinematics(M, s)
        mujoco.mj_comPos(M, s)
        return s

    def ik(self, joints, tasks, q_start, posture=None, posture_w=0.002, iters=300, tol=7e-4, damping=2e-4):
        """Damped least squares IK over the named joints, base held where it is estimated to be.
        tasks: {"point": name, "pos": xyz, "w": 1.0} or {"point": name, "axis": 0|1|2, "dir": xyz, "w": 0.2}.
        Returns ({joint: angle}, largest position error in metres)."""
        s = self.scratch_from(q_start)
        qadr = np.array([self.qadr[n] for n in joints])
        dadr = np.array([self.dadr[n] for n in joints])
        lo = np.array([M.jnt_range[self.jid[n], 0] for n in joints]) + 0.01
        hi = np.array([M.jnt_range[self.jid[n], 1] for n in joints]) - 0.01
        qref = np.array([(posture or {}).get(n, s.qpos[self.qadr[n]]) for n in joints])
        pw = np.full(len(joints), posture_w)
        jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
        err = 1.0
        for _ in range(iters):
            mujoco.mj_kinematics(M, s)
            mujoco.mj_comPos(M, s)
            rows, es, err = [], [], 0.0
            for t in tasks:
                sid = M.site(t["point"]).id
                mujoco.mj_jacSite(M, s, jp, jr, sid)
                w = t.get("w", 1.0)
                if "pos" in t:
                    e = np.asarray(t["pos"], float) - s.site_xpos[sid]
                    err = max(err, float(np.linalg.norm(e)))
                    rows.append(w * jp[:, dadr]); es.append(w * e)
                else:
                    ax = s.site_xmat[sid].reshape(3, 3)[:, t["axis"]]
                    dv = np.asarray(t["dir"], float); dv = dv / np.linalg.norm(dv)
                    rows.append(w * jr[:, dadr]); es.append(w * np.cross(ax, dv))
            q = s.qpos[qadr]
            rows.append(np.diag(pw)); es.append(pw * (qref - q))
            J, e = np.vstack(rows), np.concatenate(es)
            dq = np.linalg.solve(J.T @ J + damping * np.eye(len(joints)), J.T @ e)
            mx = np.abs(dq).max()
            if mx > 0.12:
                dq *= 0.12 / mx
            s.qpos[qadr] = np.clip(q + dq, lo, hi)
            if err < tol and mx < 2e-3:
                break
        mujoco.mj_kinematics(M, s)
        return {n: float(s.qpos[self.qadr[n]]) for n in joints}, err


kin = Kin()


STOP_Q = ("A humanoid robot is in the middle of a skill. Given the phase and what was expected, has something gone wrong "
          "enough that it should stop now so the planner can re-think? Stop for: a held object that the thumb or all the "
          "fingers no longer feel; fingertip touch when no contact was expected yet; the robot tilting more than about "
          "12 degrees; a hand that is far (more than 40 mm) from where it should be and not getting closer. Do not stop "
          "for normal progress, small body sway, or small changes in force.")
REST = {"shoulder_pitch": 0.25, "shoulder_roll": 0.16, "shoulder_yaw": 0.0, "elbow": 0.55, "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}
CARRY = {"shoulder_pitch": -0.30, "shoulder_roll": 0.20, "shoulder_yaw": 0.0, "elbow": 0.45, "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}
MIRROR = ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw")
RELAXED_FINGERS = {"thumb_CMC_FE": 0.9, "thumb_CMC_AA": 0.0, "thumb_MCP_FE": 0.15, "thumb_MCP_AA": 0.0, "thumb_IP": 0.2,
                   "index_MCP_FE": 0.25, "index_MCP_AA": 0.0, "index_PIP": 0.35, "index_DIP": 0.2,
                   "middle_MCP_FE": 0.3, "middle_MCP_AA": 0.0, "middle_PIP": 0.4, "middle_DIP": 0.25,
                   "ring_MCP_FE": 0.35, "ring_MCP_AA": 0.0, "ring_PIP": 0.45, "ring_DIP": 0.3,
                   "pinky_CMC": 0.0, "pinky_MCP_FE": 0.4, "pinky_MCP_AA": 0.0, "pinky_PIP": 0.5, "pinky_DIP": 0.3}


def arm_pose(side, pose):
    s = 1.0 if side == "left" else -1.0
    return {f"{side}_{k}_joint": (s * v if k in MIRROR else v) for k, v in pose.items()}


def is_leg(n):
    return "hip_" in n or "knee" in n or "ankle_" in n


class Stopped(Exception):
    """Jev judged that the running skill should stop."""

    def __init__(self, p, facts):
        super().__init__(f"Jev stopped the skill (p={p})")
        self.p, self.facts = p, facts


class Fell(Exception):
    """The robot is no longer upright."""


class Body:
    """The whole body. Legs and balance belong to the robot's built-in trained locomotion (velocity commands, like the
    remote). This class steers it, moves the upper body smoothly, keeps a hand on a world-frame target while the
    body sways, and lets Jev watch every skill."""

    def __init__(self):
        self.started = False
        self.target = {}                 # commanded positions of waist, head, arm and finger joints
        self.vel = (0.0, 0.0, 0.0)       # velocity command to the built-in locomotion
        self.hold = {}                   # side -> {"center", "yaw", "width", "lat"}: grasp frame the servo keeps in the world
        self.holding = {}                # side -> {"force_N": grip force when the object was taken}
        self.fin_int = {}
        self.obs = None
        self.upper = [n for n in robot.JOINTS if not is_leg(n)]
        self.gc = [n for n in self.upper if n in WAIST or any(a in n for a in ARM) or n.startswith("head_")]
        self.guard = None
        self.jev_on = True
        self.jev_log = []
        self.tickn = 0
        self.station, self._stepping = None, None
        self.on_tick = []
        self.speed = 0.0
        self._last_xy = None

    # ---------- persistence ----------
    def _save(self):
        if not self.started:
            return
        st = {"target": self.target, "hold": self.hold, "holding": self.holding, "fin_int": self.fin_int,
              "time": self.obs["time"], "xy": kin.xy}
        STATE_FILE.write_bytes(pickle.dumps(st))

    def start(self, fresh=False):
        """Take over the robot: built-in locomotion on (standing), upper body where it is. Later programs resume
        exactly where the last one stopped. After robot.reset() call body.start(fresh=True)."""
        obs = robot.observe()
        st = None
        if STATE_FILE.exists() and not fresh:
            st = pickle.loads(STATE_FILE.read_bytes())
            if abs(st["time"] - obs["time"]) > 1e-3:
                st = None
        if st:
            self.target, self.hold, self.holding, self.fin_int = st["target"], st["hold"], st["holding"], st["fin_int"]
            kin.xy = st["xy"]
        else:
            self.target = {n: obs["joint_pos"][n] for n in self.upper}
            self.hold, self.holding, self.fin_int = {}, {}, {}
            kin.xy = None
        self.vel = (0.0, 0.0, 0.0)
        kin.update(obs)
        self.obs = obs
        self.started = True
        if not obs.get("locomotion", {}).get("on"):
            self.wait(3.0)               # let the walker settle into its own stance
        return self.obs

    # ---------- one tick ----------
    def _servo(self, side, h):
        """Keep the grasp frame of one hand on its world target: one inverse-kinematics step per tick from the
        commanded arm posture and the body pose measured right now."""
        tasks = hand[side].grasp_targets(h["center"], h["yaw"], h["width"], h.get("lat", 0.0))
        joints = arm_joints(side)
        s = kin.scratch_from(self.target)
        dadr = np.array([kin.dadr[n] for n in joints])
        jp = np.zeros((3, M.nv))
        rows, es = [], []
        for f, pnt in tasks.items():
            sid = M.site(f"{side}_{f}_tip").id
            mujoco.mj_jacSite(M, s, jp, None, sid)
            rows.append(jp[:, dadr].copy())
            es.append(np.asarray(pnt) - s.site_xpos[sid])
        J, e = np.vstack(rows), np.concatenate(es)
        post = np.array([h["posture"][n] - self.target[n] for n in joints]) if h.get("posture") else np.zeros(len(joints))
        dq = np.linalg.solve(J.T @ J + 3e-4 * np.eye(len(joints)), J.T @ e + 3e-4 * 0.15 * post)
        mx = np.abs(dq).max()
        rate = h.get("rate", 0.05)
        if mx > rate:
            dq *= rate / mx
        for n, x in zip(joints, dq):
            lo, hi = kin.limits(n)
            self.target[n] = float(min(max(self.target[n] + 0.8 * x, lo + 0.01), hi - 0.01))
        h["err"] = float(np.linalg.norm(e.reshape(-1, 3), axis=1).max())

    def tick(self, n=1):
        """Let n ticks (20 ms each) pass. Returns the sensors."""
        assert self.started, "call body.start() first"
        for _ in range(n):
            for side, h in self.hold.items():
                self._servo(side, h)
            if self.obs is not None:
                for side, g in self.holding.items():     # grip reflex: keep the squeeze the hand had when it took the object
                    f = sum(self.obs["touch"][side].values())
                    if f < 0.85 * g["force_N"] and g["w"] > g["w_min"]:
                        g["w"] -= 0.0004
                    elif f > 1.4 * g["force_N"] and g["w"] < g["w0"]:
                        g["w"] += 0.0002
                    else:
                        continue
                    for nm, v in hand[side].grasp_shape(g["w"]).items():
                        if any(k in nm for k in ("thumb", "index", "middle", "ring")):
                            self.target[nm] = v
            cmd = {nm: self.target[nm] for nm in self.upper}
            for nm, i in self.fin_int.items():
                cmd[nm] = self.target[nm] + i
            robot.command(q=cmd, tau=kin.gravity_torque(self.gc))
            robot.locomotion(*self.vel)
            self.obs = robot.step(1)
            kin.update(self.obs)
            for nm in self.fin_int:
                i = self.fin_int[nm] + 10.0 * DT * (self.target[nm] - self.obs["joint_pos"][nm])
                self.fin_int[nm] = min(max(i, -0.09), 0.09)
            xy = np.array([self.obs["odometry"]["x"], self.obs["odometry"]["y"]])
            if self._last_xy is not None:
                self.speed += 0.1 * (float(np.linalg.norm(kin.xy - self._last_xy)) / DT - self.speed)
            self._last_xy = kin.xy.copy()
            self.tickn += 1
            for cb in self.on_tick:
                cb(self)
            im = self.obs["imu"]
            if abs(im["roll"]) > 0.8 or abs(im["pitch"]) > 0.8:
                self.vel = (0.0, 0.0, 0.0)
                self.guard = None
                raise Fell("the robot fell; call robot.reset() and body.start(fresh=True)")
            if self.guard is not None:
                self._guard_tick()
        return self.obs

    def wait(self, seconds):
        return self.tick(max(1, int(round(seconds / DT))))

    def stay_here(self, on=True):
        """Remember the place where the robot stands now as its work place (body.station). The walker is left to
        stand on its own; pick() refuses to close the hand while the body is still moving."""
        self.station = kin.xy.copy() if on else None
        self._stepping = None
        if not on:
            self.vel = (0.0, 0.0, 0.0)

    def settle(self, max_s=3.0):
        """Stand until the body is quiet (after walking or a big arm move)."""
        for i in range(int(max_s / DT)):
            self.tick()
            g = self.obs["imu"]["gyro"]
            if i > 15 and self.speed < 0.02 and abs(g[0]) + abs(g[1]) + abs(g[2]) < 0.12:
                break
        return self.obs

    # ---------- Jev supervision ----------
    def facts(self):
        """Named facts about the robot right now (what Jev is shown)."""
        o = self.obs
        f = {"tilt_roll_deg": round(math.degrees(o["imu"]["roll"]), 1), "tilt_pitch_deg": round(math.degrees(o["imu"]["pitch"]), 1),
             "body_speed_m_per_s": round(self.speed, 2), "walk_command": [round(v, 2) for v in self.vel],
             "feet_force_N": [o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"]],
             "note_on_feet": "the built-in walker sometimes takes a small balancing step while an arm reaches out; one foot briefly unloaded is normal"}
        for side in SIDES:
            t = o["touch"][side]
            if side in self.holding or side in self.hold or max(t.values()) > 0.1:
                f[f"{side}_hand_touch_N"] = t
            if side in self.holding:
                f[f"{side}_hand_is_supposed_to_hold_an_object"] = True
                f[f"{side}_hand_grip_force_when_taken_N"] = self.holding[side]["force_N"]
            if side in self.hold and "err" in self.hold[side]:
                f[f"{side}_hand_distance_from_its_target_mm"] = round(self.hold[side]["err"] * 1000, 1)
        return f

    def watch(self, phase, expect, extra=None):
        """Have Jev watch from now on: every 0.4 s it sees the facts and judges whether to stop. A stop takes effect
        one check later (0.4 s), which covers Jev's own answer time. Raises Stopped inside the running skill."""
        self.guard = {"phase": phase, "expect": expect, "extra": extra, "pending": None, "n": 0, "t0": self.obs["time"]} if self.jev_on else None

    def unwatch(self):
        self.guard = None

    def _guard_tick(self):
        g = self.guard
        g["n"] += 1
        if g["n"] % 20:
            return
        if g["pending"] is not None and g["pending"]["p"] > 0.7:
            v = g["pending"]
            self.guard = None
            self.vel = (0.0, 0.0, 0.0)
            raise Stopped(v["p"], v["facts"])
        f = self.facts()
        f.update(phase=g["phase"], expected=g["expect"], seconds_in_phase=round(self.obs["time"] - g["t0"], 1))
        if g["extra"]:
            f.update(g["extra"]())
        try:
            p = jev.ask(f, {"stop": ("noul", STOP_Q)})["stop"]
        except Exception as e:           # Jev unreachable: carry on without it, and say so
            p, f["jev_error"] = 0.0, str(e)[:80]
        g["pending"] = {"p": p, "facts": f}
        self.jev_log.append({"t": self.obs["time"], "phase": g["phase"], "p_stop": p})

    def verify(self, claim, facts=None):
        """Ask Jev whether a claim holds given fresh facts. Returns the probability (None if Jev is unreachable)."""
        f = self.facts()
        if facts:
            f.update(facts)
        try:
            return jev.ask(f, {"ok": ("noul", claim)})["ok"]
        except Exception:
            return None

    def status(self):
        o = self.obs
        tot = o["foot"]["left"]["force_N"] + o["foot"]["right"]["force_N"]
        return {"upright": bool(abs(o["imu"]["roll"]) < 0.35 and abs(o["imu"]["pitch"]) < 0.5 and tot > 200),
                "tilt_deg": [round(math.degrees(o["imu"]["roll"]), 1), round(math.degrees(o["imu"]["pitch"]), 1)],
                "odometry": o["odometry"], "speed_m_per_s": round(self.speed, 2),
                "holding": {s: True for s in self.holding}, "touch": o["touch"]}

    # ---------- upper body ----------
    def move(self, goal: dict, duration: float, settle: float = 0.0):
        """Move waist, head, arm or finger joints to absolute targets (rad) along a smooth minimum-jerk path."""
        assert not any(is_leg(k) for k in goal), "the legs belong to the built-in locomotion"
        for side in SIDES:               # a joint move of an arm ends its world-frame hold
            if side in self.hold and any(k in goal for k in arm_joints(side)):
                del self.hold[side]
        start = {n: self.target[n] for n in goal}
        n_ticks = max(1, int(round(duration / DT)))
        for i in range(1, n_ticks + 1):
            s = smooth(i / n_ticks)
            for n, g in goal.items():
                lo, hi = kin.limits(n)
                self.target[n] = min(max(start[n] + s * (g - start[n]), lo), hi)
            self.tick()
        if settle:
            self.wait(settle)
        return self.obs

    def rest_arms(self, sides=SIDES, duration=1.6):
        """Arms hanging relaxed at the sides, fingers loosely curled (a hand that holds something keeps its grip)."""
        g = {}
        for side in sides:
            g.update(arm_pose(side, REST))
            if side not in self.holding:
                g.update({f"{side[0]}h_{side}_{k}": v for k, v in RELAXED_FINGERS.items()})
        return self.move(g, duration)

    def carry_pose(self, side, duration=1.8):
        """Bring a hand (and what it holds) in front of the belly, close to the body: the pose to walk with."""
        return self.move(arm_pose(side, CARRY), duration, settle=0.3)

    # ---------- walking: steering the built-in locomotion ----------
    # The trained walker follows clear single commands well (turn, forward, back, sideways) and small mixed ones
    # badly, so the body is steered the way a person drives it with the remote: one stick at a time.
    def _run(self, cmd, done, timeout):
        """Hold one velocity command until done() is true, then stop and let the walker come to rest."""
        t_end = self.obs["time"] + timeout
        cmd = np.asarray(cmd, float)
        ok = False
        while self.obs["time"] < t_end:
            if done():
                ok = True
                break
            cur = np.asarray(self.vel, float)
            self.vel = tuple(float(v) for v in cur + np.clip(cmd - cur, -0.03, 0.03))   # ramp in over about 0.3 s
            self.tick()
        self.vel = (0.0, 0.0, 0.0)
        self.wait(0.7)
        return ok

    def _err(self, goal):
        o = self.obs["odometry"]
        e = np.asarray(goal) - kin.xy
        return e, yaw_R(o["yaw"])[:2, :2].T @ e, o["yaw"]

    def turn_to(self, yaw, tol=0.10, timeout=25.0):
        """Turn on the spot to face world heading `yaw` (rad)."""
        w = 0.6                           # this walker turns sluggishly below that
        ye = lambda: (yaw - self.obs["odometry"]["yaw"] + math.pi) % (2 * math.pi) - math.pi
        for _ in range(3):
            if abs(ye()) < tol:
                break
            sgn = 1.0 if ye() > 0 else -1.0
            self._run([0.0, 0.0, sgn * w], lambda: sgn * ye() < 0.10, timeout)
        return abs(ye()) < tol + 0.05

    def _go(self, goal, final_yaw, tol, timeout):
        # Measured on this walker: it follows "forward" and "turn left" well, "turn right" weakly, and it drifts
        # sideways while walking (more with an arm held out). So the walk is steered on the course actually travelled
        # over the last second, not on the heading, the way a boat is steered with leeway.
        t_end = self.obs["time"] + timeout
        v = 0.30
        hist, best, worse = [], 1e9, 0
        while self.obs["time"] < t_end:
            e, eb, yaw = self._err(goal)
            dist = float(np.linalg.norm(e))
            if dist < tol:
                break
            hist.append(kin.xy.copy())
            if len(hist) > 50:
                hist.pop(0)
            d = hist[-1] - hist[0]
            course = math.atan2(d[1], d[0]) if (len(hist) >= 25 and np.linalg.norm(d) > 0.06) else yaw
            bearing = math.atan2(e[1], e[0])
            ce = (bearing - course + math.pi) % (2 * math.pi) - math.pi
            he = (bearing - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(he) > 1.3:                     # facing away: turn on the spot first
                cmd = np.array([0.0, 0.0, 0.6 if he > 0 else -0.6])
                hist = []
            else:
                cmd = np.array([v, 0.0, float(np.clip(1.6 * ce, -0.8, 0.6))])
            cur = np.asarray(self.vel, float)
            self.vel = tuple(float(x) for x in cur + np.clip(cmd - cur, -0.03, 0.03))
            self.tick()
            if dist < best - 0.004:
                best, worse = dist, 0
            else:
                worse += 1
            if best < 0.40 and worse > 40:        # passed the closest point
                break
        self.vel = (0.0, 0.0, 0.0)
        self.wait(0.8)
        if final_yaw is not None:
            self.turn_to(final_yaw, tol=0.2, timeout=18.0)
            e, eb, yaw = self._err(goal)          # a turn drifts the body back: step forward or back to trim
            if abs(eb[0]) > 0.12:
                sx = 1.0 if eb[0] > 0 else -1.0
                self._run([sx * 0.25, 0.0, 0.0], lambda: sx * self._err(goal)[1][0] < 0.05, 8.0)

    def walk_to(self, x, y, yaw=None, tol=0.15, yaw_tol=0.3, timeout=90.0):
        """Walk to a place on the floor (world x, y of the pelvis) and, if given, end facing `yaw` (rad, 0 = +x,
        positive to the left): turn toward the goal, walk at it, turn to the final heading. The built-in walker is
        robust but imprecise: expect to arrive within about 0.2 m and 0.3 rad, and check the returned odometry.
        Jev watches the walk and stops it if the grip or the balance is lost.
        Returns {"ok", "odometry", "error_m", "yaw_error_rad"}."""
        carrying = [s for s in SIDES if s in self.holding]
        expect = "walking across the floor; the robot stays upright" + (
            f"; the {' and '.join(carrying)} hand keeps holding its object (thumb and at least one finger keep feeling it)" if carrying else "")
        goal = np.array([x, y], float)
        self.stay_here(False)
        self.watch("walk", expect)
        try:
            self._go(goal, yaw, tol, timeout)
            self.unwatch()
            self.settle()
        except Stopped as s:
            self.vel = (0.0, 0.0, 0.0)
            self.settle()
            return {"ok": False, "stopped_by": "jev", "p_stop": s.p, "facts": s.facts, "odometry": self.obs["odometry"]}
        o = self.obs["odometry"]
        err = float(np.linalg.norm(goal - kin.xy))
        ye = ((yaw - o["yaw"] + math.pi) % (2 * math.pi) - math.pi) if yaw is not None else 0.0
        return {"ok": bool(err < tol + 0.08 and abs(ye) < yaw_tol + 0.08), "odometry": o, "error_m": round(err, 3), "yaw_error_rad": round(ye, 3)}

    def walk(self, forward=0.0, left=0.0, turn=0.0, **kw):
        """Relative walk in the robot's current heading frame: metres forward and left, then `turn` radians (positive
        to the left)."""
        o = self.obs["odometry"]
        g = kin.xy + yaw_R(o["yaw"])[:2, :2] @ np.array([forward, left])
        return self.walk_to(float(g[0]), float(g[1]), yaw=o["yaw"] + turn, **kw)


body = Body()
atexit.register(body._save)


class Hand:
    """One Sharpa Wave hand. Pads: kin.point("<side>_<finger>_tip") (pad faces its +z). Palm: "<side>_palm", "<side>_hand_c"."""

    def __init__(self, side):
        self.side = side

    def joints(self, fingers=FINGERS):
        return finger_joints(self.side, fingers)

    def touch(self):
        return dict(body.obs["touch"][self.side])

    def pads(self):
        return {f: kin.point(f"{self.side}_{f}_tip") for f in FINGERS}

    def set(self, joints: dict, duration=0.8):
        """Move finger joints given by short name, e.g. {"index_PIP": 0.8}."""
        pre = f"{self.side[0]}h_{self.side}_"
        goal = {pre + k: v for k, v in joints.items()}
        for n in goal:
            body.fin_int.setdefault(n, 0.0)
        return body.move(goal, duration)

    def open(self, duration=0.8, spread=0.0):
        g = {}
        for f in FINGERS:
            for j in FINGER_JOINTS[f]:
                g[j] = 0.0
        g.update({"thumb_CMC_FE": 0.2, "index_MCP_AA": spread, "ring_MCP_AA": -spread, "pinky_MCP_AA": -spread})
        return self.set(g, duration)

    def close_until_touch(self, fingers=FINGERS, joints=("MCP_FE", "PIP", "DIP", "IP", "CMC_FE"), rate=0.6, force=0.4,
                          squeeze=0.12, max_s=4.0):
        """Curl the given fingers at `rate` rad/s; each finger stops when its pad feels `force` newtons, then squeezes
        `squeeze` rad more. Returns {finger: {"touch_N", "stopped_by": "touch"|"limit"|"time"}}."""
        pre = f"{self.side[0]}h_{self.side}_"
        act = {f: [pre + j for j in FINGER_JOINTS[f] if any(j.endswith(k) for k in joints)] for f in fingers}
        for f in act:
            for n in act[f]:
                body.fin_int.setdefault(n, 0.0)
        state = {f: "moving" for f in fingers}
        for _ in range(int(max_s / DT)):
            t = body.obs["touch"][self.side]
            for f in fingers:
                if state[f] != "moving":
                    continue
                if t[f] >= force:
                    state[f] = "touch"
                    for n in act[f]:
                        body.target[n] = min(body.target[n] + squeeze, kin.limits(n)[1])
                    continue
                at_limit = True
                for n in act[f]:
                    hi = kin.limits(n)[1]
                    if body.target[n] < hi - 0.02:
                        body.target[n] = min(body.target[n] + rate * DT, hi)
                        at_limit = False
                if at_limit:
                    state[f] = "limit"
            body.tick()
            if all(v != "moving" for v in state.values()):
                break
        body.wait(0.3)
        t = body.obs["touch"][self.side]
        return {f: {"touch_N": t[f], "stopped_by": state[f] if state[f] != "moving" else "time"} for f in fingers}


    # ---------- three-finger pinch (thumb against index + middle), placed by arm IK ----------
    def _pinch_table(self):
        if not hasattr(self, "_pt"):
            import json
            T = json.loads((Path(__file__).parent / "pinch_table.json").read_text())[self.side]
            self._pt = (T["joints"], sorted(int(k) for k in T["table"]), {int(k): np.array(v) for k, v in T["table"].items()},
                        1.0 if np.cross(np.array(T["t"]), np.array(T["u"]))[0] > 0 else -1.0)
        return self._pt

    def pinch_shape(self, width_m):
        """Finger joint angles that put the thumb pad face to face with the index and middle pads, `width_m` apart."""
        joints, widths, shapes, _ = self._pinch_table()
        w = min(max(width_m * 1000, widths[0]), widths[-1])
        lo = max(k for k in widths if k <= w)
        hi = min(k for k in widths if k >= w)
        f = 0.0 if hi == lo else (w - lo) / (hi - lo)
        return dict(zip(joints, ((1 - f) * shapes[lo] + f * shapes[hi]).tolist()))

    # ---------- five-finger grasp, placed by arm IK and held in the world by the servo ----------
    LAT = 0.010       # the hand sits 10 mm toward its index side, so index, middle and ring all land on the object

    def grasp_shape(self, width_m, spread=0.0):
        """Finger angles for a grasp opening of `width_m`: the thumb faces index and middle (from the pinch table),
        ring and pinky take the same curl as the middle finger, so the four fingers form one row opposite the thumb.
        spread = 1 stretches ring and pinky out and fans the four fingers apart (the open hand of a reach)."""
        sh = self.pinch_shape(width_m)
        pre = f"{self.side[0]}h_{self.side}_"
        for j in ("MCP_FE", "MCP_AA", "PIP", "DIP"):
            sh[pre + "ring_" + j] = sh[pre + "middle_" + j]
            sh[pre + "pinky_" + j] = sh[pre + "middle_" + j]
        sh[pre + "pinky_CMC"] = 0.0
        if spread:
            for f, k in (("ring", 0.55), ("pinky", 0.35)):          # outer fingers straighter than the middle one
                for j in ("MCP_FE", "PIP", "DIP"):
                    sh[pre + f"{f}_{j}"] *= (1.0 - spread * (1.0 - k))
            for f, a in (("index", 0.12), ("ring", -0.10), ("pinky", -0.20)):
                n = pre + f + "_MCP_AA"
                lo, hi = kin.limits(n)
                sh[n] = float(min(max(sh[n] + spread * a, lo + 0.02), hi - 0.02))
        return sh

    def grasp_targets(self, center, yaw, width, lat=0.0):
        """Pad targets of thumb, index and middle for a palm-down grasp around `center`: the thumb on the -axis side,
        the fingers on the +axis side, axis = (cos yaw, sin yaw). Ring and pinky follow beside the middle finger."""
        c = np.asarray(center, float)
        a = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        t = self._pinch_table()[3] * np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        h = width / 2 + 0.004
        c = c + t * lat
        return {"thumb": c - a * h, "index": c + a * h + t * 0.009, "middle": c + a * h - t * 0.009}

    def grasp_ik(self, center, yaw, width, lat=0.0, seed=None):
        """Arm angles that put the pads on their targets, starting from natural arm postures (elbow down, wrist
        straight). Returns (goal, error_m)."""
        tasks = [{"point": f"{self.side}_{f}_tip", "pos": pnt} for f, pnt in self.grasp_targets(center, yaw, width, lat).items()]
        start = dict(body.target)
        start.update(self.grasp_shape(width))
        seeds = [seed] if seed else [arm_pose(self.side, sd) for sd in (
            {"shoulder_pitch": -0.6, "shoulder_roll": 0.25, "shoulder_yaw": 0.0, "elbow": 1.0, "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0},
            {"shoulder_pitch": -0.8, "shoulder_roll": 0.1, "shoulder_yaw": -0.6, "elbow": 1.2, "wrist_roll": -0.8, "wrist_pitch": 0.0, "wrist_yaw": 0.3},
            {"shoulder_pitch": -0.5, "shoulder_roll": 0.5, "shoulder_yaw": 0.6, "elbow": 0.9, "wrist_roll": 0.8, "wrist_pitch": 0.0, "wrist_yaw": -0.3})] + [None]
        best = None
        for sd in seeds:
            q0 = dict(start)
            if sd:
                q0.update(sd)
            goal, err = kin.ik(arm_joints(self.side), tasks, q0, posture=sd, posture_w=0.003)
            if best is None or err < best[1] - 5e-4:
                best = (goal, err)
            if err < 0.003:
                break
        return best

    def lowest_point(self, joints: dict):
        """Height of the lowest point of this hand (any finger, any link) if the given joints were at these angles
        and the body stayed where it is now."""
        q = dict(body.target)
        q.update(joints)
        s = kin.scratch_from(q)
        pre = f"{self.side[0]}h_"
        low = 1e9
        for g in range(M.ngeom):
            if not M.body(M.geom_bodyid[g]).name.startswith(pre):
                continue
            R = s.geom_xmat[g].reshape(3, 3)
            c, h = M.geom_aabb[g, :3], M.geom_aabb[g, 3:]
            z = float(s.geom_xpos[g][2] + R[2] @ c - np.abs(R[2]) @ h)
            low = min(low, z)
        return low

    def reach(self, center, yaw=0.0, width=0.074, duration=2.0, fingers=True, lat=None, spread=0.0, stop_on_touch=False):
        """Bring the grasp to `center` (world), opened to `width`. The first reach plans a natural arm posture and
        moves the joints smoothly; after that the hand is held on its world target by the servo (it stays put while
        the body sways) and further reaches glide in a straight line. Returns {"ok", "error_mm"}."""
        side = self.side
        lat = self.LAT if lat is None else lat
        c = np.asarray(center, float)
        h = body.hold.get(side)
        if h is None:
            goal, err = self.grasp_ik(c, yaw, width, lat)
            if err > 0.008:
                return {"ok": False, "error_mm": round(err * 1000, 1), "why": "out of reach for this hand at this angle from here"}
            # Come in the way a person does: fold the forearm up first so the hand rises close to the chest, then
            # reach out and down onto the target. A direct swing from the side would sweep the opened fingers across
            # whatever stands between (a table edge).
            posture = dict(goal)
            sh = {}
            if fingers:
                sh = self.grasp_shape(width, spread)
                for n in sh:
                    body.fin_int.setdefault(n, 0.0)
            if float(kin.point(f"{side}_hand_c")[2]) < c[2] - 0.05:
                # 1) lift the hand close in front of the body to above the target's height, 2) carry it out level to
                # a point 8 cm above the target, 3) let the servo (which follows the body's small movements) lower it.
                pz, _ = kin.pelvis_pose()
                hd = body.obs["odometry"]["yaw"]
                sgn = 1.0 if side == "left" else -1.0
                hi = c + [0, 0, 0.08]
                ready = np.array([pz[0], pz[1], hi[2]]) + yaw_R(hd) @ np.array([0.18, sgn * 0.22, 0.0])
                g1, e1 = self.grasp_ik(ready, yaw, width, lat)
                g2, e2 = self.grasp_ik(hi, yaw, width, lat, seed=g1)
                if e1 < 0.012 and e2 < 0.010:
                    body.move({**g1, **sh}, 1.4)
                    body.move(g2, max(1.0, 0.6 * duration))
                    h = body.hold[side] = {"center": hi.copy(), "yaw": float(yaw), "width": float(width), "lat": lat, "posture": dict(g2)}
                    for _ in range(100):
                        body.tick()
                        if h.get("err", 1.0) < 0.008:
                            break
                    return self.reach(c, yaw, width, 0.9, fingers=fingers, lat=lat, spread=spread, stop_on_touch=stop_on_touch)
            body.move({**goal, **sh}, duration)
            h = body.hold[side] = {"center": c.copy(), "yaw": float(yaw), "width": float(width), "lat": lat, "posture": posture}
        else:
            c0, y0, w0 = h["center"].copy(), h["yaw"], h["width"]
            sh1 = self.grasp_shape(width, spread) if fingers else {}
            sh0 = {n: body.target[n] for n in sh1}
            for n in sh1:
                body.fin_int.setdefault(n, 0.0)
            n_ticks = max(1, int(round(duration / DT)))
            base_touch = dict(body.obs["touch"][side])        # fingers can brush each other while they change shape
            for i in range(1, n_ticks + 1):
                s = smooth(i / n_ticks)
                h["center"], h["yaw"], h["width"] = c0 + s * (c - c0), y0 + s * (yaw - y0), w0 + s * (width - w0)
                for n in sh1:
                    body.target[n] = sh0[n] + s * (sh1[n] - sh0[n])
                body.tick()
                if stop_on_touch and s > 0.4 and any(v > base_touch[f] + 0.6 for f, v in body.obs["touch"][side].items()):
                    return {"ok": True, "touched": True, "error_mm": round(h.get("err", 0) * 1000, 1)}
        for _ in range(75):
            body.tick()
            if h.get("err", 1.0) < 0.004:
                break
        return {"ok": h["err"] < 0.012, "error_mm": round(h["err"] * 1000, 1)}

    def free(self):
        """Stop holding the hand on a world target (the arm keeps its posture)."""
        body.hold.pop(self.side, None)

    def pick(self, center, yaw=0.0, width=0.05, lift=0.12, clearance=0.012, squeeze=0.014, surface_z=None):
        """Pick an object with the whole hand, palm down: look at it, reach with the hand opened wide, come straight
        down while closing to the object's size, close the thumb against index and middle, wrap ring and pinky until
        they touch, lift. Jev watches the reach and the lift.
        `center`: where the pads meet the object (for a box: its middle, about 24 mm below the top face); `width`: its
        size along the grasp axis; `yaw`: direction from thumb to fingers in the world (0 = +x); `surface_z`: height
        of the surface the object stands on. With `surface_z` the grasp is raised as far as needed for every fingertip
        to stay 8 mm clear of that surface, and the descent stops at once if a finger feels anything.
        Returns {"ok", "fingers_touching", "touch_N", "jev_held", "raised_mm"} or {"ok": False, "stage"/"stopped_by", ...}."""
        side = self.side
        c = np.asarray(center, float)
        open_w = width + 2 * clearance
        raised = 0.0
        if surface_z is not None:                 # keep the whole hand off the table: check the open and the closed shape
            for _ in range(3):
                goal, err = self.grasp_ik(c, yaw, open_w, self.LAT)
                low = min(self.lowest_point({**goal, **self.grasp_shape(open_w)}),
                          self.lowest_point({**goal, **self.grasp_shape(max(width - 2 * squeeze, 0.004))}))
                need = surface_z + 0.008 - low
                if need <= 0.0005:
                    break
                c = c + [0, 0, need]
                raised += need
        body.stay_here(True)
        try:
            eyes.look_at(c)
            body.watch("reach", "the open hand moves to a place above the object and then down around it; no fingertip touches anything yet")
            wide = min(width + 0.045, 0.09)          # the hand opens wide while it reaches, like a person's,
            r = self.reach(c + [0, 0, 0.10], yaw, wide, 2.2, spread=1.0)
            if not r["ok"]:
                body.unwatch()
                return {"ok": False, "stage": "hover", **r}
            for _ in range(250):                     # go down only when the hand is over the object and the feet are still
                body.tick()
                if body.hold[side].get("err", 1.0) < 0.006 and body.speed < 0.05:
                    break
            if body.hold[side].get("err", 1.0) > 0.03:   # the body has moved too far from the object for this arm
                body.unwatch()
                self.free()
                body.rest_arms((side,), 1.4)
                return {"ok": False, "stage": "hover", "why": "the robot drifted away from the object while reaching; walk back to it and try again",
                        "odometry": body.obs["odometry"]}
            tl = {"hover": body.obs["time"]}
            r = self.reach(c, yaw, open_w, 1.4, stop_on_touch=True)       # and closes toward the object's size as it comes down
            tl["down"] = body.obs["time"]
            body.unwatch()
            if r.get("touched"):                     # a finger met something on the way down: stay just above it
                c = body.hold[side]["center"].copy() + [0, 0, 0.004]
                self.reach(c, yaw, open_w, 0.3)
            elif not r["ok"]:
                self.reach(c + [0, 0, 0.10], yaw, open_w, 1.0)
                return {"ok": False, "stage": "descend", **r}
            self.reach(c, yaw, width + 0.002, 0.5)
            pre = f"{side[0]}h_{side}_"
            tight = {n: v for n, v in self.grasp_shape(max(width - 2 * squeeze, 0.004)).items()
                     if any(f in n for f in ("thumb", "index", "middle"))}
            tl["sized"] = body.obs["time"]
            body.move(tight, 0.5, settle=0.2)
            tl["thumb_closed"] = body.obs["time"]
            self.close_until_touch(("ring", "pinky"), joints=("MCP_FE", "PIP", "DIP"), rate=0.8, force=0.3, squeeze=0.06, max_s=1.2)
            tl["wrapped"] = body.obs["time"]
            t0 = self.touch()
            w_close = max(width - 2 * squeeze, 0.004)
            body.holding[side] = {"force_N": round(sum(t0.values()), 1), "w": w_close, "w0": w_close + 0.004, "w_min": max(w_close - 0.02, 0.004)}
            body.watch("lift", "the hand lifts the object straight up; the thumb and the fingers keep feeling it")
            self.reach(c + [0, 0, lift], yaw, width, 1.6, fingers=False)
            body.unwatch()
            body.wait(0.4)
        except Stopped as s:
            return {"ok": False, "stopped_by": "jev", "p_stop": s.p, "facts": s.facts}
        t = self.touch()
        touching = [f for f in FINGERS if t[f] > 0.2]
        ok = t["thumb"] > 0.2 and len(touching) >= 2
        if not ok:
            body.holding.pop(side, None)
        p = body.verify("The hand closed on an object and then rose. Do the touch readings show that the object came up with the hand and is held?",
                        {"hand": side, "thumb_force_now_N": t["thumb"], "finger_forces_now_N": {f: t[f] for f in FINGERS if f != "thumb"},
                         "number_of_digits_pressing_on_the_object": len(touching), "total_grip_force_when_closed_N": round(sum(t0.values()), 1),
                         "total_grip_force_after_lift_N": round(sum(t.values()), 1), "hand_rose_mm": round(lift * 1000),
                         "note": "an empty closed hand reads 0 N on every pad"})
        return {"ok": bool(ok), "fingers_touching": touching, "touch_N": t, "touch_when_closed_N": t0, "jev_held": p, "raised_mm": round(raised * 1000, 1), "times": tl}

    def carry(self, duration=2.0, forward=0.20, out=0.20, up=0.20, width=0.05):
        """Bring the hand and what it holds in front of the belly (`forward`, `out` to the hand's side and `up` from
        the pelvis, in metres), palm down, then lock the arm there: the pose to walk with. Returns {"still_held", ...}."""
        side = self.side
        p, R = kin.pelvis_pose()
        yaw = body.obs["odometry"]["yaw"]
        sgn = 1.0 if side == "left" else -1.0
        c = np.array([p[0], p[1], p[2]]) + yaw_R(yaw) @ np.array([forward, sgn * out, up])
        if side in body.hold:            # prefer the folded-arm posture: elbow bent, forearm close to the chest
            body.hold[side]["posture"] = arm_pose(side, {"shoulder_pitch": 0.2, "shoulder_roll": 0.15, "shoulder_yaw": 0.0, "elbow": 1.5,
                                                         "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0})
        r = self.reach(c, yaw, width, duration, fingers=False)
        body.wait(0.3)
        self.free()                      # from here the arm keeps this posture relative to the body
        other = "left" if side == "right" else "right"
        if other not in body.holding:    # the free arm hangs at the side, out of the way
            body.hold.pop(other, None)
            body.rest_arms((other,), 1.2)
        t = self.touch()
        return {"still_held": bool(t["thumb"] > 0.2 and sum(v > 0.2 for v in t.values()) >= 2), "touch_N": t, "reach": r}

    def place(self, point, yaw=0.0, width=0.05, duration=2.2, tol=0.035):
        """Move the held object so the grasp centre is at `point` (world) and let go: for dropping into a box, give a
        point above its opening. Jev watches the move. Returns {"ok", "released", "error_mm"}."""
        try:
            eyes.look_at(point)
            body.watch("place", "the hand carries the held object to a place and holds it there; the thumb and fingers keep feeling it until release")
            self.free()                  # plan a fresh, natural arm posture for this reach
            r = self.reach(point, yaw, width, duration, fingers=False)
            body.unwatch()
            tips = [kin.point(f"{self.side}_{f}_tip") for f in ("thumb", "index", "middle")]
            at = 0.5 * tips[0] + 0.25 * (tips[1] + tips[2])          # where the held object really is
            r["object_at"] = [round(float(x), 3) for x in at]
            if float(np.linalg.norm(at - np.asarray(point, float))) > tol:
                return {"ok": False, "released": False, **r}
            before = self.touch()
            self.release()
            body.wait(0.4)
        except Stopped as s:
            return {"ok": False, "released": False, "stopped_by": "jev", "p_stop": s.p, "facts": s.facts}
        return {"ok": True, "released": True, "error_mm": r["error_mm"], "object_was_at": r["object_at"], "touch_before_release_N": before, "touch_after_N": self.touch()}

    def place_in_box(self, center_xy, half=0.13, top_z=0.90, width=0.05):
        """Drop the held object into an open box: `center_xy` is the middle of its opening, `half` the half-size of
        the opening that is safe to aim at, `top_z` the height of its rim. Picks a drop point inside the opening that
        this hand can reach from where the robot stands, holds the object 12 cm above the rim there and lets go.
        Returns {"ok", "released", "drop_point"} or {"ok": False, "why", "pelvis_to_box_m", "bearing_rad"}."""
        side = self.side
        p, _ = kin.pelvis_pose()
        yaw = body.obs["odometry"]["yaw"]
        c = np.asarray(center_xy, float)
        to_box = c - p[:2]
        bearing = math.atan2(to_box[1], to_box[0])
        best = None
        for fx in (0.0, -0.5, 0.5, -1.0, 1.0):          # candidates across the opening, nearest the middle first
            for fy in (0.0, -0.5, 0.5, -1.0, 1.0):
                pt = np.array([c[0] + fx * half, c[1] + fy * half, top_z + 0.12])
                for gy in (bearing, bearing - 0.5, bearing + 0.5, yaw):
                    goal, err = self.grasp_ik(pt, gy, width, self.LAT)
                    if err < 0.008 and (best is None or np.linalg.norm(pt[:2] - c) < np.linalg.norm(best[0][:2] - c) - 1e-6):
                        best = (pt, gy)
                    if best is not None and best[0] is pt:
                        break
            if best is not None and abs(fx) < 1e-9:
                break
        if best is None:
            return {"ok": False, "released": False, "why": "no point above the box opening is within reach of this hand from here",
                    "pelvis_to_box_m": round(float(np.linalg.norm(to_box)), 2), "bearing_rad": round((bearing - yaw + math.pi) % (2 * math.pi) - math.pi, 2),
                    "hint": "stand about 0.45 m from the box centre, facing it"}
        r = self.place(best[0], best[1], width, tol=0.06)
        r["drop_point"] = [round(float(x), 3) for x in best[0]]
        return r

    def release(self, width=0.085, duration=0.7):
        """Open the whole hand."""
        body.holding.pop(self.side, None)
        sh = self.grasp_shape(width)
        for n in sh:
            body.fin_int.setdefault(n, 0.0)
        return body.move(sh, duration, settle=0.2)


hand = {"left": Hand("left"), "right": Hand("right")}


class Eyes:
    """Head camera with depth. Positions come out in the world frame the robot keeps from its feet."""

    def look(self, yaw=None, pitch=None, duration=0.8):
        g = {}
        if yaw is not None:
            g["head_yaw_joint"] = yaw
        if pitch is not None:
            g["head_pitch_joint"] = pitch
        if g:
            body.move(g, duration, settle=0.2)

    def look_at(self, xyz, duration=0.8):
        """Point the head camera at a world point."""
        goal, _ = kin.ik(["head_yaw_joint", "head_pitch_joint"], [], body.target)
        best, bq = 1e9, None
        cam_axis = 2
        for it in range(60):
            s = kin.scratch_from(body.target | (bq or {}))
            cp, cR = kin.camera_pose(s)
            v = np.asarray(xyz, float) - cp
            v /= np.linalg.norm(v)
            e = np.cross(-cR[:, cam_axis], v)
            if np.linalg.norm(e) < 2e-3:
                break
            jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
            mujoco.mj_jacBody(M, s, jp, jr, M.cam_bodyid[M.camera("head_cam").id])
            cols = [kin.dadr["head_yaw_joint"], kin.dadr["head_pitch_joint"]]
            J = jr[:, cols]
            dq = np.linalg.lstsq(J, e, rcond=None)[0]
            cur = bq or {n: body.target[n] for n in ("head_yaw_joint", "head_pitch_joint")}
            bq = {n: float(np.clip(cur[n] + 0.7 * dq[i], *kin.limits(n))) for i, n in enumerate(("head_yaw_joint", "head_pitch_joint"))}
        if bq:
            body.move(bq, duration, settle=0.2)

    def snap(self):
        """One picture: {"rgb", "depth_m", "points": HxWx3 world coordinates of every pixel}."""
        c = robot.camera()
        kin.update(body.obs if body.obs else robot.observe())
        cp, cR = kin.camera_pose()
        h, w = c["depth_m"].shape
        f = 0.5 * h / math.tan(math.radians(float(M.cam_fovy[M.camera("head_cam").id])) / 2)
        u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
        z = c["depth_m"]
        cam = np.stack([u * z / f, -v * z / f, -z], axis=-1)
        c["points"] = cam @ cR.T + cp
        return c

    def find_color(self, rgb_lo, rgb_hi, snap=None, min_pixels=30):
        """Find the largest blob whose colour lies between rgb_lo and rgb_hi. Returns None or
        {"center": xyz of the visible surface centroid, "top_z", "min", "max", "pixels", "mask"}."""
        import cv2
        c = snap or self.snap()
        mask = cv2.inRange(c["rgb"], np.array(rgb_lo, np.uint8), np.array(rgb_hi, np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n < 2:
            return None
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[k, cv2.CC_STAT_AREA] < min_pixels:
            return None
        sel = lab == k
        pts = c["points"][sel]
        pts = pts[np.isfinite(pts).all(axis=1) & (c["depth_m"][sel] < 5)]
        return {"center": pts.mean(axis=0), "top_z": float(np.percentile(pts[:, 2], 95)), "min": pts.min(axis=0), "max": pts.max(axis=0),
                "pixels": int(stats[k, cv2.CC_STAT_AREA]), "mask": sel}

    def find_cube(self, snap=None, size=0.05):
        """The orange cube. The centre comes from the visible top face (the highest orange points).
        Returns None or {"center": xyz, "top_z", "pixels", "extent_min", "extent_max"}."""
        import cv2
        c = snap or self.snap()
        r, g, b = (c["rgb"][..., k].astype(int) for k in range(3))
        mask = ((r > 170) & (g > 70) & (g < 215) & (b < 100) & (r > g + 25)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n < 2:
            return None
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[k, cv2.CC_STAT_AREA] < 30:
            return None
        pts = c["points"][lab == k]
        top_z = float(np.percentile(pts[:, 2], 90))
        top = pts[pts[:, 2] > top_z - 0.006]
        lo, hi = top.min(axis=0), top.max(axis=0)
        ctr = np.array([float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), top_z - size / 2])
        return {"center": ctr, "top_z": top_z, "surface_z": top_z - size, "pixels": int(stats[k, cv2.CC_STAT_AREA]), "extent_min": lo, "extent_max": hi}


eyes = Eyes()

from jev import jev  # noqa: E402
