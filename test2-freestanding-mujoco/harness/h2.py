"""Hand-written harness for the H2 Plus + Sharpa Wave. No trained parts: kinematics, a quasi-static balance
controller, stepping, arm reaching, finger closing on touch, and a colour/depth object finder.

    from h2 import body, hand, eyes, kin

Everything here runs on the robot's own sensors (joint encoders, pelvis IMU, sole force sensors, fingertip touch,
head camera) and the manufacturer's kinematic model. State is kept between programs in ./.h2_state.pkl.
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
        self.anchor = "left"
        self.anchor_pos = None
        self.mass = float(M.body_subtreemass[self.pelvis])

    def update(self, obs):
        d = self.d
        for n, v in obs["joint_pos"].items():
            d.qpos[self.qadr[n]] = v
        d.qpos[3:7] = obs["imu"]["quat_wxyz"]
        d.qpos[0:3] = 0.0
        mujoco.mj_kinematics(M, d)
        s = d.site_xpos[self.sole[self.anchor]].copy()
        if self.anchor_pos is None:
            base_xy = np.array([obs["odometry"]["x"], obs["odometry"]["y"]])
            self.anchor_pos = np.array([base_xy[0] + s[0], base_xy[1] + s[1], 0.0])
        d.qpos[0:3] = self.anchor_pos - s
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


class Body:
    """Balance, posture, stepping and arm moves. Call body.tick() (or any move) to let time pass: every tick the
    legs are re-solved so both soles stay where they are planted and the centre of mass stays over the support."""

    def __init__(self):
        self.started = False
        self.target = {}                 # commanded joint positions (all 75)
        self.feet = {}                   # side -> (xyz, yaw): where each sole is planted (or its swing target)
        self.pelvis_des = None           # desired pelvis position
        self.pelvis_yaw = 0.0
        self.pelvis_pitch = 0.0
        self.height = None
        self.com_target = None           # xy the centre of mass is steered to
        self.support = "both"
        self.obs = None
        self.ik = mujoco.MjData(M)
        self.leg_dofs = np.array([kin.dadr[n] for s in SIDES for n in leg_joints(s)])
        self.cols = np.concatenate([np.arange(6), self.leg_dofs])
        self.log = []
        self.on_tick = []
        self.gc = [n for n in robot.JOINTS if n in WAIST or any(a in n for a in ARM) or n.startswith("head_")]
        self.fin_int = {}
        self.k_com = 0.6
        self.k_dcm = 2.0
        self.com_prev, self.com_v = None, np.zeros(2)
        self.swing = None
        self.f_lp = {"left": 0.0, "right": 0.0}

    # ---------- persistence ----------
    def _save(self):
        if not self.started:
            return
        st = {k: getattr(self, k) for k in ("target", "feet", "pelvis_des", "pelvis_yaw", "pelvis_pitch", "height", "com_target", "support")}
        st.update(anchor=kin.anchor, anchor_pos=kin.anchor_pos, time=self.obs["time"], ikq=self.ik.qpos.copy(), fin_int=self.fin_int)
        STATE_FILE.write_bytes(pickle.dumps(st))

    def start(self, fresh=False):
        """Take over the robot. First call (or after a reset): stiffen the legs and start balancing where it stands.
        Later programs resume exactly where the last one stopped."""
        obs = robot.observe()
        st = None
        if STATE_FILE.exists() and not fresh:
            st = pickle.loads(STATE_FILE.read_bytes())
            if abs(st["time"] - obs["time"]) > 1e-3:
                st = None                 # the robot moved without us (reset): start over
        kp, kd = {}, {}
        for s in SIDES:
            for j in LEG:
                kp[f"{s}_{j}_joint"], kd[f"{s}_{j}_joint"] = LEG_GAINS[j]
        robot.set_gains(kp=kp, kd=kd)
        if st:
            for k in ("target", "feet", "pelvis_des", "pelvis_yaw", "pelvis_pitch", "height", "com_target", "support", "fin_int"):
                setattr(self, k, st[k])
            kin.anchor, kin.anchor_pos = st["anchor"], st["anchor_pos"]
            kin.update(obs)
            self.ik.qpos[:] = st["ikq"]
        else:
            kin.anchor, kin.anchor_pos = "left", None
            kin.update(obs)
            self.target = dict(obs["joint_pos"])
            p, R = kin.pelvis_pose()
            self.pelvis_yaw = math.atan2(R[1, 0], R[0, 0])
            self.pelvis_pitch = 0.0
            for s in SIDES:
                fp, fR = kin.point(f"{s}_sole"), kin.frame(f"{s}_sole")
                self.feet[s] = (np.array([fp[0], fp[1], 0.0]), math.atan2(fR[1, 0], fR[0, 0]))
            kin.anchor_pos = self.feet["left"][0].copy()
            kin.update(obs)
            p, _ = kin.pelvis_pose()
            self.pelvis_des = p.copy()
            self.height = float(p[2])
            self.support = "both"
            self.com_target = self._support_centre()
            self.ik.qpos[:] = kin.d.qpos
            self.fin_int = {}
        self.obs = obs
        self.started = True
        return obs

    # ---------- balance core ----------
    def _single_support_point(self, side):
        """Where the centre of mass should sit over one foot: under the ankle roll axis (the roll motor is weak, 19 Nm,
        so the pressure centre can only move about 25 mm either side of that axis), nudged 5 mm toward the other foot."""
        fp, fy = self.feet[side]
        R = yaw_R(fy)
        sid = kin.sole[side]
        A = kin.d.xanchor[kin.jid[f"{side}_ankle_roll_joint"]]
        Rs = kin.d.site_xmat[sid].reshape(3, 3)
        dy = float((kin.d.site_xpos[sid] - A) @ Rs[:, 1])          # sole centre relative to the roll axis, along the foot's y
        inward = -1.0 if side == "left" else 1.0
        return fp[:2] + R[:2, 1] * (-dy + 0.005 * inward)

    def _support_centre(self):
        if self.support == "both":
            c = 0.5 * (self.feet["left"][0][:2] + self.feet["right"][0][:2])
            return c + yaw_R(self.pelvis_yaw)[:2, 0] * 0.01
        return self._single_support_point(self.support)

    def _legs_ik(self, iters=4):
        """Leg joint angles that put the pelvis at pelvis_des (upright, pelvis_yaw) with both soles at self.feet."""
        s = self.ik
        for n, v in self.target.items():      # upper body as commanded (does not change the leg solution)
            s.qpos[kin.qadr[n]] = v
        Rp = yaw_R(self.pelvis_yaw) @ np.array([[math.cos(self.pelvis_pitch), 0, math.sin(self.pelvis_pitch)], [0, 1, 0],
                                                [-math.sin(self.pelvis_pitch), 0, math.cos(self.pelvis_pitch)]])
        jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(M, s)
            mujoco.mj_comPos(M, s)
            rows, es = [], []
            mujoco.mj_jacBody(M, s, jp, jr, kin.pelvis)
            rows += [jp[:, self.cols].copy(), jr[:, self.cols].copy()]
            es += [self.pelvis_des - s.xpos[kin.pelvis], rot_err(s.xmat[kin.pelvis].reshape(3, 3), Rp)]
            for side in SIDES:
                sid = kin.sole[side]
                mujoco.mj_jacSite(M, s, jp, jr, sid)
                fp, fy = self.feet[side]
                rows += [jp[:, self.cols].copy(), jr[:, self.cols].copy()]
                es += [fp - s.site_xpos[sid], rot_err(s.site_xmat[sid].reshape(3, 3), yaw_R(fy))]
            J, e = np.vstack(rows), np.concatenate(es)
            dq = np.linalg.solve(J.T @ J + 1e-6 * np.eye(len(self.cols)), J.T @ e)
            mx = np.abs(dq).max()
            if mx > 0.2:
                dq *= 0.2 / mx
            full = np.zeros(M.nv)
            full[self.cols] = dq
            mujoco.mj_integratePos(M, s.qpos, full, 1.0)
        out = {}
        for side in SIDES:
            for n in leg_joints(side):
                lo, hi = kin.limits(n)
                out[n] = float(min(max(s.qpos[kin.qadr[n]], lo + 0.01), hi - 0.01))
        return out

    def tick(self, n=1):
        """Let n ticks (20 ms each) pass while balancing. Returns the sensors."""
        assert self.started, "call body.start() first"
        for _ in range(n):
            com = kin.com()
            err = self.com_target - com[:2]
            step = self.k_com * err * DT                # the pelvis follows the centre-of-mass error (integral action)
            nrm = np.linalg.norm(step)
            if nrm > 0.10 * DT:
                step *= 0.10 * DT / nrm
            self.pelvis_des[:2] += step
            self.pelvis_des[2] = self.height
            self.target.update(self._legs_ik())
            tau = kin.gravity_torque(self.gc)
            # legs: feed forward the torque of the ground force the balance law asks for (also removes sag).
            # Balance law (capture point): the pressure centre is pushed past the capture point, away from the
            # target, so the centre of mass is driven back to the target. The ankles realise it as torque.
            v = (com[:2] - self.com_prev) / DT if self.com_prev is not None else np.zeros(2)
            self.com_prev = com[:2].copy()
            self.com_v += 0.35 * (v - self.com_v)
            xi = com[:2] + self.com_v / OMEGA
            pstar = xi + self.k_dcm * (xi - self.com_target)
            W = kin.mass * 9.81
            pl, pr = kin.d.site_xpos[kin.sole["left"]], kin.d.site_xpos[kin.sole["right"]]
            ax = (pr - pl)[:2]
            a = float(np.clip(np.dot(com[:2] - pl[:2], ax) / max(np.dot(ax, ax), 1e-6), 0.0, 1.0))
            share = {"left": 1.0 - a, "right": a}
            if self.swing:                              # a lifted foot carries nothing
                share = {sd: float(sd != self.swing) for sd in SIDES}
            jp = np.zeros((3, M.nv))
            for sd in SIDES:
                names = leg_joints(sd)
                dofs = [kin.dadr[nm] for nm in names]
                ff = kin.d.qfrc_bias[dofs].copy()
                if share[sd] > 0.02:
                    sid = kin.sole[sd]
                    R = kin.d.site_xmat[sid].reshape(3, 3)
                    c = kin.d.site_xpos[sid]
                    off = R.T @ (np.array([pstar[0], pstar[1], 0.0]) - np.array([c[0], c[1], 0.0]))
                    ay = float((kin.d.xanchor[kin.jid[f"{sd}_ankle_roll_joint"]] - c) @ R[:, 1])   # roll axis in the sole frame
                    lx = float(np.clip(off[0], -0.07, 0.09))
                    ly = float(np.clip(off[1], ay - 0.022, ay + 0.022))
                    pt = c + R @ np.array([lx, ly, 0.0])
                    mujoco.mj_jac(M, kin.d, jp, None, pt, M.site_bodyid[sid])
                    ff -= jp[2, dofs] * (W * share[sd])
                for nm, t in zip(names, ff):
                    tau[nm] = float(t)
            self.dbg = {"pstar": pstar.copy(), "xi": xi.copy(), "share": share, "tau": tau}
            cmd = dict(self.target)
            for nme, i in self.fin_int.items():
                cmd[nme] = self.target[nme] + i
            robot.command(q=cmd, tau=tau)
            self.obs = robot.step(1)
            kin.update(self.obs)
            for nme in self.fin_int:                    # finger joints have dry friction: small integral term
                i = self.fin_int[nme] + 10.0 * DT * (self.target[nme] - self.obs["joint_pos"][nme])
                self.fin_int[nme] = min(max(i, -0.09), 0.09)
            for cb in self.on_tick:
                cb(self)
        return self.obs

    def wait(self, seconds):
        return self.tick(max(1, int(round(seconds / DT))))

    def settle(self, max_s=4.0, tol=0.003):
        """Wait until the body has stopped shifting (the pelvis moves to re-centre the weight after every arm move)."""
        for i in range(int(max_s / DT)):
            self.tick()
            e = self.com_target - kin.com()[:2]
            if i > 10 and np.linalg.norm(e) < tol and np.linalg.norm(self.com_v) < 0.006:
                break
        return self.obs

    def status(self):
        """Balance facts: where the centre of mass is relative to the support, foot loads, tilt."""
        com = kin.com()
        o = self.obs
        tot = o["foot"]["left"]["force_N"] + o["foot"]["right"]["force_N"]
        return {"com_error_mm": [round(float(x) * 1000, 1) for x in (self.com_target - com[:2])],
                "left_load_share": round(o["foot"]["left"]["force_N"] / tot, 2) if tot > 1 else None,
                "foot": o["foot"], "tilt_deg": [round(math.degrees(o["imu"]["roll"]), 1), round(math.degrees(o["imu"]["pitch"]), 1)],
                "pelvis": [round(float(x), 3) for x in kin.pelvis_pose()[0]], "support": self.support,
                "upright": bool(abs(o["imu"]["roll"]) < 0.35 and abs(o["imu"]["pitch"]) < 0.5 and tot > 200)}

    # ---------- upper body ----------
    def move(self, goal: dict, duration: float, settle: float = 0.0):
        """Move upper-body or finger joints to absolute targets (rad) along a smooth path while balancing."""
        assert not any(("hip_" in k or "knee" in k or "ankle_" in k) for k in goal), "the legs belong to the balance controller"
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

    def set_height(self, z, duration=2.0):
        """Raise or lower the pelvis (crouch) to height z above the floor."""
        z0 = self.height
        for i in range(1, int(duration / DT) + 1):
            self.height = z0 + smooth(i * DT / duration) * (z - z0)
            self.tick()
        return self.obs

    def lean(self, pitch, duration=2.0):
        """Pitch the pelvis forward (positive, rad) by bending at the hips; the centre of mass stays over the feet."""
        p0 = self.pelvis_pitch
        for i in range(1, int(duration / DT) + 1):
            self.pelvis_pitch = p0 + smooth(i * DT / duration) * (pitch - p0)
            self.tick()
        return self.obs

    def arm_ik(self, side, tasks, joints=None, posture=None, with_waist=False):
        """Solve the arm (optionally with the waist) for point/axis tasks. Returns (goal, error_m)."""
        joints = joints or (arm_joints(side) + (list(WAIST) if with_waist else []))
        return kin.ik(joints, tasks, self.target, posture=posture)

    def reach(self, side, tasks, duration=2.5, with_waist=False, posture=None, refine=1, max_err=0.02):
        """Move the arm so the tasks hold (see kin.ik), then correct once from the measured posture.
        Returns {"ok", "error_mm"}; nothing moves if the first solution misses by more than max_err."""
        goal, err = self.arm_ik(side, tasks, with_waist=with_waist, posture=posture)
        if err > max_err:
            return {"ok": False, "error_mm": round(err * 1000, 1), "why": "out of reach for this arm from here"}
        self.move(goal, duration)
        for _ in range(refine):
            self.settle()
            goal, err = self.arm_ik(side, tasks, with_waist=with_waist, posture=posture)
            self.move(goal, 0.6)
        self.settle(1.5)
        pos_tasks = [t for t in tasks if "pos" in t]
        real = max((float(np.linalg.norm(np.asarray(t["pos"]) - kin.point(t["point"]))) for t in pos_tasks), default=0.0)
        return {"ok": real < 0.015, "error_mm": round(real * 1000, 1)}

    # ---------- stepping ----------
    def shift(self, support, duration=3.0, settle=0.8):
        """Shift the weight: support = "left", "right" or "both"."""
        self.support = support
        if support != "both":
            kin.anchor, kin.anchor_pos = support, self.feet[support][0].copy()
        c0, c1 = self.com_target.copy(), self._support_centre()
        prev = c0
        for i in range(1, int(duration / DT) + 1):
            c = c0 + smooth(i * DT / duration) * (c1 - c0)
            self.pelvis_des[:2] += c - prev              # move the pelvis with the target; the loop only trims
            self.com_target, prev = c, c
            self.tick()
        self.wait(settle)
        return self.status()

    def step(self, side, dx=0.0, dy=0.0, dyaw=0.0, lift=0.04, swing_s=2.0, world=None):
        """Take one step with `side` foot: move it by (dx forward, dy left, dyaw) in the robot's own heading frame.
        Shifts the weight to the other foot first, and back to both feet afterwards."""
        other = "right" if side == "left" else "left"
        st = self.shift(other)
        for _ in range(150):                             # wait until the body is still and centred over the stance foot
            e = self.com_target - kin.com()[:2]
            if np.linalg.norm(e) < 0.004 and np.linalg.norm(self.com_v) < 0.01:
                break
            self.tick()
        load = self.obs["foot"][side]["force_N"]
        if load > 0.25 * kin.mass * 9.81:
            self.shift("both")
            return {"ok": False, "why": f"could not unload the {side} foot ({load:.0f} N still on it)", "status": st}
        kin.anchor, kin.anchor_pos = other, self.feet[other][0].copy()
        self.swing = side
        p0, y0 = self.feet[side]
        d = yaw_R(self.pelvis_yaw) @ np.array([dx, dy, 0.0]) if world is None else np.array([world[0], world[1], 0.0])
        p1, y1 = p0 + d, y0 + dyaw
        n = int(swing_s / DT)
        for i in range(1, n + 1):
            s = i / n
            z = lift * math.sin(math.pi * min(1.0, s / 0.85)) if s < 0.85 else 0.0
            a = smooth(min(1.0, s / 0.8))
            self.feet[side] = (np.array([p0[0] + a * d[0], p0[1] + a * d[1], max(z, 0.0)]), y0 + a * dyaw)
            self.tick()
            if s > 0.5 and self.obs["foot"][side]["force_N"] > 40:
                break
        fp = kin.point(f"{side}_sole")
        self.swing = None
        for sd in SIDES:                                 # re-read where both soles really are (a foot can twist a little)
            q, Rf = kin.point(f"{sd}_sole"), kin.frame(f"{sd}_sole")
            self.feet[sd] = (np.array([q[0], q[1], 0.0]), math.atan2(Rf[1, 0], Rf[0, 0]))
        kin.anchor_pos = self.feet[other][0].copy()
        self.ik.qpos[:] = kin.d.qpos
        p, _ = kin.pelvis_pose()
        self.pelvis_des[:2] = p[:2]
        self.wait(0.3)
        self.pelvis_yaw = 0.5 * (self.feet["left"][1] + self.feet["right"][1])
        st = self.shift("both")
        return {"ok": st["upright"], "moved": [round(float(fp[0] - p0[0]), 3), round(float(fp[1] - p0[1]), 3)], "status": st}

    def walk(self, forward=0.0, left=0.0, turn=0.0, step_len=0.10, max_steps=60, tol=0.04):
        """Walk slowly, one foot at a time: `forward` and `left` in metres in the robot's heading frame at the start,
        `turn` in rad (positive = to the left). Each cycle moves the leading foot one short step and brings the other
        foot up beside it, then checks the robot's odometry and corrects. Stops at the first step that fails."""
        o = self.obs["odometry"]
        yaw0 = o["yaw"]
        goal = np.array([o["x"], o["y"]]) + yaw_R(yaw0)[:2, :2] @ np.array([forward, left])
        yaw_goal = yaw0 + turn
        steps = 0
        while steps < max_steps:
            o = self.obs["odometry"]
            rem_xy = yaw_R(o["yaw"])[:2, :2].T @ (goal - np.array([o["x"], o["y"]]))
            rem_yaw = (yaw_goal - o["yaw"] + math.pi) % (2 * math.pi) - math.pi
            # every step also creeps about 2.5 cm forward (the body rocks on the stance foot), so a cycle of two
            # steps advances about 5 cm more than commanded; aim short by that much and stop inside the tolerance
            fx = rem_xy[0] - CREEP
            d = np.array([np.clip(fx, -step_len, step_len), np.clip(0.7 * rem_xy[1], -0.05, 0.05), np.clip(0.8 * rem_yaw, -0.20, 0.20)])
            if abs(rem_xy[0]) < tol + CREEP and rem_xy[0] > -tol:
                d[0] = min(d[0], 0.0) if rem_xy[0] < CREEP else d[0]
            if abs(rem_xy[1]) < 0.05 and abs(left) < 1e-6:      # small sideways and heading errors are left alone
                d[1] = 0.0
            if abs(rem_yaw) < 0.08:
                d[2] = 0.0
            if abs(rem_xy[0]) < tol + CREEP and abs(d[1]) < 1e-3 and abs(d[2]) < 1e-3:
                break
            lead = "left" if (d[1] > 5e-3 or d[2] > 0.02) else "right"
            trail = "right" if lead == "left" else "left"
            mid = 0.5 * (self.feet["left"][0][:2] + self.feet["right"][0][:2])
            lin = yaw_R(o["yaw"])[:2, :2] @ d[:2]
            rot = yaw_R(d[2])[:2, :2]
            moves = {sd: lin + rot @ (self.feet[sd][0][:2] - mid) - (self.feet[sd][0][:2] - mid) for sd in SIDES}   # a turn swings both feet around the point between them
            for side in (lead, trail):
                r = self.step(side, dyaw=float(d[2]), world=moves[side])
                steps += 1
                if not r["ok"]:
                    return {"ok": False, "steps": steps, "why": r.get("why", "lost balance"),
                            "left_to_go": [round(float(x), 3) for x in (*rem_xy, rem_yaw)], "status": self.status()}
        o = self.obs["odometry"]
        return {"ok": True, "steps": steps, "odometry": o, "status": self.status()}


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

    def pinch_targets(self, center, yaw, width):
        """Pad targets for a palm-down pinch around `center`: the thumb on the side toward -axis, index and middle on
        the +axis side, where axis = (cos yaw, sin yaw) in the world. yaw = 0 puts the thumb nearest the robot when it faces +x."""
        c = np.asarray(center, float)
        a = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        t = self._pinch_table()[3] * np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        h = width / 2 + 0.004
        return {"thumb": c - a * h, "index": c + a * h + t * 0.009, "middle": c + a * h - t * 0.009}

    def pinch_ik(self, center, yaw, width, seed=None):
        """Arm joint angles that put the three pads on their pinch targets. Returns (goal, error_m)."""
        tasks = [{"point": f"{self.side}_{f}_tip", "pos": pnt} for f, pnt in self.pinch_targets(center, yaw, width).items()]
        start = dict(body.target)
        start.update(self.pinch_shape(width))
        best = None
        sgn = 1.0 if self.side == "left" else -1.0
        seeds = [seed] if seed else [None] + [
            {f"{self.side}_{k}_joint": (sgn * v if k in ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw") else v) for k, v in sd.items()}
            for sd in ({"shoulder_pitch": -0.6, "shoulder_roll": 0.25, "shoulder_yaw": 0.0, "elbow": 1.0, "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0},
                       {"shoulder_pitch": -0.8, "shoulder_roll": 0.1, "shoulder_yaw": -0.6, "elbow": 1.2, "wrist_roll": -0.8, "wrist_pitch": 0.0, "wrist_yaw": 0.3},
                       {"shoulder_pitch": -0.5, "shoulder_roll": 0.5, "shoulder_yaw": 0.6, "elbow": 0.9, "wrist_roll": 0.8, "wrist_pitch": 0.0, "wrist_yaw": -0.3},
                       {"shoulder_pitch": -1.0, "shoulder_roll": 0.2, "shoulder_yaw": 0.0, "elbow": 0.6, "wrist_roll": 1.5, "wrist_pitch": 0.0, "wrist_yaw": 0.6})]
        for sd in seeds:
            q0 = dict(start)
            if sd:
                q0.update(sd)
            goal, err = kin.ik(arm_joints(self.side), tasks, q0, posture_w=0.0005)
            if best is None or err < best[1] - 1e-4:
                best = (goal, err)
            if err < 0.002 and sd is None:
                break
        return best

    def pinch_at(self, center, yaw, width, duration=1.5, fingers=True, refine=2):
        """Move the arm (and set the finger shape for `width`) so the pinch sits at `center`. Corrects twice from
        the measured posture, because the body shifts a little when the arm reaches out."""
        goal, err = self.pinch_ik(center, yaw, width)
        if err > 0.006:
            return {"ok": False, "error_mm": round(err * 1000, 1), "why": "out of reach for this hand at this angle"}
        if fingers:
            sh = self.pinch_shape(width)
            for n in sh:
                body.fin_int.setdefault(n, 0.0)
            goal.update(sh)
        body.move(goal, duration)
        for _ in range(refine):
            body.settle()
            g, err = self.pinch_ik(center, yaw, width, seed={n: body.target[n] for n in arm_joints(self.side)})
            body.move(g, 0.5)
        body.settle(1.5)
        tt = self.pinch_targets(center, yaw, width)
        miss = max(float(np.linalg.norm(kin.point(f"{self.side}_{f}_tip") - pnt)) for f, pnt in tt.items())
        return {"ok": miss < 0.012, "error_mm": round(miss * 1000, 1)}

    def tuck(self, duration=0.6):
        """Curl ring and pinky into the palm so they stay out of the way of a pinch."""
        return self.set({"ring_MCP_FE": 1.45, "ring_PIP": 1.55, "ring_DIP": 0.9, "pinky_MCP_FE": 1.45, "pinky_PIP": 1.55, "pinky_DIP": 0.9}, duration)

    def pick(self, center, yaw=0.0, width=0.05, clearance=0.012, hover=0.10, squeeze=0.010, lift=0.12):
        """Whole pick with a palm-down pinch: open above the object, come straight down, close on it, lift.
        `center` is where the pad centres should meet the object (for a box: its middle, about 15 mm below the top face);
        `width` is the object's size along the pinch axis. Returns {"ok", "touch_N", ...}; ok means thumb and a finger feel it after the lift."""
        c = np.asarray(center, float)
        open_w = width + 2 * clearance
        self.tuck(0.5)
        r = self.pinch_at(c + [0, 0, hover], yaw, open_w, duration=2.5)
        if not r["ok"]:
            return {"ok": False, "stage": "hover", **r}
        r = self.pinch_at(c, yaw, open_w, duration=1.6)
        if not r["ok"]:
            self.pinch_at(c + [0, 0, hover], yaw, open_w, duration=1.2)
            return {"ok": False, "stage": "descend", **r}
        body.move(self.pinch_shape(width + 0.002), 0.5)
        body.move(self.pinch_shape(max(width - 2 * squeeze, 0.004)), 0.5, settle=0.3)
        t0 = self.touch()
        self.pinch_at(c + [0, 0, lift], yaw, width, duration=1.6, fingers=False, refine=1)
        body.wait(0.3)
        t = self.touch()
        ok = t["thumb"] > 0.2 and (t["index"] > 0.2 or t["middle"] > 0.2)
        return {"ok": bool(ok), "touch_N": t, "touch_at_close_N": t0}

    def release(self, width=0.08, duration=0.6):
        """Open the pinch."""
        return body.move(self.pinch_shape(width), duration, settle=0.2)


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
        return {"center": ctr, "top_z": top_z, "pixels": int(stats[k, cv2.CC_STAT_AREA]), "extent_min": lo, "extent_max": hi}


eyes = Eyes()
