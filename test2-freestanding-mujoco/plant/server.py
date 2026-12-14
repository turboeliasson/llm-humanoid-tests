"""The robot: a free-standing Unitree H2 Plus with two Sharpa Wave hands in MuJoCo. Stands in for the real machine.

    python plant/server.py --name NAME [--scenario pick] [--seed 0]

Two Unix sockets under /run/robot (or $ROBOT_RUN_DIR, which local mode sets, see plant/localplant.py):
  NAME.sock     what the robot itself offers (sensors, motor commands, camera, operator reset). World-writable.
  NAME.op.sock  operator only (root): ground truth, scenario reset, trajectory dump, shutdown.
Physics advances only on "step". One tick = 20 ms = 10 physics steps of 2 ms. Motor PD runs at the physics rate.
Messages: 4-byte big-endian length + JSON, both ways.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import socket
import struct
import threading
from collections import deque
from pathlib import Path

import sys
from setups import step_refusal   # plant/setups.py: what each setup's programs may do
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "walk"))
from walker import Walker  # noqa: E402  (trained leg policy: the robot's built-in locomotion)

ROOT = Path(__file__).resolve().parent.parent
RUN = Path(os.environ.get("ROBOT_RUN_DIR", "/run/robot"))
TICK = 0.02
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SCENARIOS = {"pick": {"base_x": 0.0}, "walk": {"base_x": -1.0}, "carry": {"base_x": 0.0}, "stand": {"base_x": -1.0}}


def recv(conn):
    h = b""
    while len(h) < 4:
        c = conn.recv(4 - len(h))
        if not c:
            return None
        h += c
    n = struct.unpack(">I", h)[0]
    buf = bytearray()
    while len(buf) < n:
        c = conn.recv(min(1 << 20, n - len(buf)))
        if not c:
            return None
        buf += c
    return json.loads(buf)


def send(conn, obj):
    b = json.dumps(obj, separators=(",", ":")).encode()
    conn.sendall(struct.pack(">I", len(b)) + b)


class Plant:
    def __init__(self, name, scenario, seed=0):
        self.name = name
        self.m = mujoco.MjModel.from_binary_path(str(ROOT / "model" / "scene.mjb"))
        self.m.opt.noslip_iterations = 4      # held objects must not creep out of a firm grip (soft-contact artefact)
        self.d = mujoco.MjData(self.m)
        self.q_stand = np.load(ROOT / "model" / "standing_qpos.npy")
        m = self.m
        self.sub = int(round(TICK / m.opt.timestep))
        self.jn, self.qadr, self.dadr = [], [], []
        for a in range(m.nu):
            j = m.actuator_trnid[a, 0]
            self.jn.append(m.joint(j).name)
            self.qadr.append(int(m.jnt_qposadr[j]))
            self.dadr.append(int(m.jnt_dofadr[j]))
        self.qadr, self.dadr = np.array(self.qadr), np.array(self.dadr)
        self.idx = {n: i for i, n in enumerate(self.jn)}
        self.kp0 = m.actuator_gainprm[:, 0].copy()
        self.kd0 = -m.actuator_biasprm[:, 2].copy()
        fr = m.actuator_forcerange[:, 1].copy()
        self.tau_max = np.where(fr > 0, fr, 5.0)
        self.lo, self.hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.pelvis = m.body("pelvis").id
        self.cube = m.body("cube").id
        self.cube_q = int(m.jnt_qposadr[m.joint("cube_free").id])
        self.cube_q0 = m.qpos0[self.cube_q:self.cube_q + 7].copy()
        self.pads = {}
        for side in ("left", "right"):
            for f in FINGERS:
                self.pads[m.geom(f"{side[0]}h_{side}_{f}_elastomer").id] = (side, f)
        self.foot_geoms = {}
        for g in range(m.ngeom):
            n = m.geom(g).name
            for side in ("left", "right"):
                if n.startswith(f"{side}_foot") and n.endswith("_collision"):
                    self.foot_geoms[g] = side
        self.sole = {s: m.site(f"{s}_sole").id for s in ("left", "right")}
        self.rng = np.random.default_rng(seed)   # sensor noise (odometry); --seed, 0 in every published run
        self.lock = threading.Lock()
        self.rq, self.rout = queue.Queue(), queue.Queue()
        threading.Thread(target=self._render_loop, daemon=True).start()
        self.img_dir = RUN / name
        self.img_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.img_dir, 0o755)
        self.img_n = 0
        self.budget, self.walking_policy = 1e9, False   # robot seconds left, and loco allowed: the operator sets both per program
        self.stats = {"resets": 0, "falls": 0, "ticks": 0, "camera": 0, "first_fall_t": None, "max_cube_lift": -1.0}
        self.traj = []
        self.events = []
        self.furniture = {"table_top", "table_leg", "bin_stand", "bin_floor", "bin_wall0", "bin_wall1", "bin_wall2", "bin_wall3"}
        self.hand_hits = set()
        self.strict_setup()
        self.walker = Walker(self.m, self.d)
        self.legs = np.array([self.idx[j] for j in self.walker.action_joints])
        self.loco, self.vel = False, (0.0, 0.0, 0.0)
        self.reset(scenario, count=False)

    # ---------- state ----------
    def reset(self, scenario=None, count=True):
        m, d = self.m, self.d
        if scenario:
            self.scenario = scenario
        t = d.time
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.qpos0
        d.qpos[:len(self.q_stand)] = self.q_stand
        d.qpos[0] += SCENARIOS[self.scenario]["base_x"]
        d.qpos[self.cube_q:self.cube_q + 7] = self.cube_q0
        d.time = t if count else 0.0
        self.q_cmd = d.qpos[self.qadr].copy()
        self.tau_cmd = np.zeros(m.nu)
        self.set_gains(self.kp0, self.kd0)
        d.ctrl[:] = self.q_cmd
        mujoco.mj_forward(m, d)
        self.fallen = False
        self.hold = 0.0
        self.strict_reset()
        self.loco, self.vel = False, (0.0, 0.0, 0.0)
        self.walker.reset()
        if count:
            self.stats["resets"] += 1
            self.events.append({"t": round(d.time, 2), "event": "reset"})
        self.traj.append((d.time, d.qpos.astype(np.float32).copy()))

    def set_gains(self, kp, kd):
        m = self.m
        self.kp, self.kd = np.asarray(kp, float).copy(), np.asarray(kd, float).copy()
        m.actuator_gainprm[:, 0] = self.kp
        m.actuator_biasprm[:, 1] = -self.kp
        m.actuator_biasprm[:, 2] = -self.kd

    def tick(self):
        m, d = self.m, self.d
        d.ctrl[:] = np.clip(self.q_cmd, self.lo, self.hi)
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self.dadr] = np.clip(self.tau_cmd, -self.tau_max, self.tau_max)
        if self.loco:                      # built-in locomotion owns the 12 leg motors
            d.qfrc_applied[self.dadr[self.legs]] = 0.0
            self.walker.step(*self.vel)
        for _ in range(self.sub):
            mujoco.mj_step(m, d)
        self.stats["ticks"] += 1
        self.traj.append((d.time, d.qpos.astype(np.float32).copy()))
        z = d.xpos[self.pelvis][2]
        up = d.xmat[self.pelvis].reshape(3, 3)[2, 2]
        if not self.fallen and (z < 0.55 or up < 0.5):
            self.fallen = True
            self.stats["falls"] += 1
            if self.stats["first_fall_t"] is None:
                self.stats["first_fall_t"] = round(d.time, 2)
            self.events.append({"t": round(d.time, 2), "event": "fall", "pelvis_z": round(float(z), 3)})
        for i in range(d.ncon):                # hands touching furniture (not the cube): counted for the referee
            c = d.contact[i]
            for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                bn = m.body(m.geom_bodyid[g]).name
                if bn[:3] in ("rh_", "lh_") and m.geom(other).name in self.furniture:
                    self.stats["hand_furniture_ticks"] = self.stats.get("hand_furniture_ticks", 0) + 1
                    key = f"{bn.split('_', 1)[1]} on {m.geom(other).name}"
                    if key not in self.hand_hits:
                        self.events.append({"t": round(d.time, 2), "event": "hand hit", "what": key, "tip_z": round(float(d.xpos[m.geom_bodyid[g]][2]), 3)})
                    self.hand_hits.add(key)
                    break
            else:
                continue
            break
        lift = float(d.xpos[self.cube][2]) - 0.025 - 1.00
        self.stats["max_cube_lift"] = max(self.stats["max_cube_lift"], round(lift, 4))
        ok = lift >= 0.10 and z > 0.80 and up > 0.90
        self.hold = self.hold + TICK if ok else 0.0
        self.stats["max_lift_hold_s"] = round(max(self.stats.get("max_lift_hold_s", 0.0), self.hold), 2)
        self.strict_tick(ok)

    # ---------- measurements for the strict referee (controller/referee.py, strict_record) ----------
    # Where each number comes from is in docs/strict-referee.md. controller/referee.py repeats these values and
    # tests/test_strict_referee.py checks that the two files agree.
    STILL_MAX_SPEED = 0.05      # m/s of horizontal pelvis speed; settled standing in local episodes stayed below 0.04
    STILL_MIN_SOLE_N = 73.0     # N on each sole: 10% of the robot's weight (74.58 kg * 9.81 m/s^2 = 732 N)
    WINDOW_TICKS = 150          # 3 s of 20 ms ticks: the walk task's "at least 3 seconds"

    def strict_setup(self):
        """Geoms the per-tick contact checks need. Called once, before the first reset."""
        m = self.m
        self.cube_geom = m.geom("cube_geom").id
        self.cube_dof = int(m.jnt_dofadr[m.joint("cube_free").id])
        self.hand_side = {}             # every geom of the two hands -> "left" or "right"
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            if bn[:3] in ("rh_", "lh_"):
                self.hand_side[g] = "right" if bn[0] == "r" else "left"

    def strict_reset(self):
        """A reset puts the robot and the cube back at the start, so holds, releases and standing start over."""
        self.hand_hold = self.pinch_hold = self.still = 0.0
        self.pelvis_xy = deque(maxlen=self.WINDOW_TICKS)
        self.pelvis_prev = None
        self.in_hand = None             # (t, cube centre, cube speed) on the last tick a hand touched the cube
        self.release = None             # the last time the hands let go of the cube
        self.flight, self.flight_ticks = None, 0   # the release whose free flight is still being followed
        self.bin_release = None         # the release that put the cube into the bin
        self.bin_pending = False        # the cube went into the bin in a hand; its next release is the one
        self.was_in_bin = False

    def strict_tick(self, ok):
        """One tick of the strict referee's measurements. ok: this tick extends the original lift hold."""
        m, d = self.m, self.d
        right = other = hand = any_touch = False
        first, pads, f6 = None, set(), np.zeros(6)
        sole = {"left": 0.0, "right": 0.0}
        for i in range(d.ncon):
            c = d.contact[i]
            if self.cube_geom in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == self.cube_geom else c.geom1
                side = self.hand_side.get(o)
                any_touch, hand = True, hand or side is not None
                if side == "right":
                    right = True
                    if o in self.pads:
                        pads.add(self.pads[o][1])
                else:
                    other = True
                if side is None and first is None:
                    first = m.geom(o).name or m.body(m.geom_bodyid[o]).name
            for g in (c.geom1, c.geom2):
                if g in self.foot_geoms:
                    mujoco.mj_contactForce(m, d, i, f6)
                    sole[self.foot_geoms[g]] += abs(f6[0])
        st = self.stats
        # pick: the lift hold, with the cube touching the right hand and nothing else, and no leaning, on every tick
        held = ok and right and not other and not self.leaning()
        self.hand_hold = self.hand_hold + TICK if held else 0.0
        st["max_hand_hold_s"] = round(max(st.get("max_hand_hold_s", 0.0), self.hand_hold), 2)
        pinch = held and "thumb" in pads and len(pads) > 1        # measured only: thumb pad and a finger pad on it
        self.pinch_hold = self.pinch_hold + TICK if pinch else 0.0
        st["max_pinch_hold_s"] = round(max(st.get("max_pinch_hold_s", 0.0), self.pinch_hold), 2)
        # walk: standing still = slow pelvis, both soles loaded, nothing else of the robot touching anything
        xy = d.xpos[self.pelvis][:2].copy()
        speed = 0.0 if self.pelvis_prev is None else float(np.linalg.norm(xy - self.pelvis_prev)) / TICK
        self.pelvis_prev = xy
        self.pelvis_xy.append((float(xy[0]), float(xy[1])))
        still = speed < self.STILL_MAX_SPEED and min(sole.values()) >= self.STILL_MIN_SOLE_N and not self.leaning()
        self.still = self.still + TICK if still else 0.0
        # carry: where the cube was when the hands let go of it, and its free flight after that
        cube = [round(float(x), 4) for x in d.xpos[self.cube]]
        if hand:
            v = float(np.linalg.norm(d.qvel[self.cube_dof:self.cube_dof + 3]))
            self.in_hand, self.flight = (round(d.time, 2), cube, round(v, 3)), None
        elif self.in_hand is not None:      # the last hand let go on this tick
            t0, p0, v0 = self.in_hand
            self.release = {"t": t0, "cube": p0, "speed_mps": v0, "flight_s": None, "flight_xy_m": None, "first_touch": None}
            self.in_hand, self.flight, self.flight_ticks = None, self.release, 0
            if self.bin_pending:
                self.bin_release, self.bin_pending = self.release, False
        if self.flight is not None:
            if any_touch:                   # the first thing the cube touches after the release
                f = self.flight
                f.update(flight_s=round(self.flight_ticks * TICK, 2), first_touch=first,
                         flight_xy_m=round(math.hypot(cube[0] - f["cube"][0], cube[1] - f["cube"][1]), 3))
                self.flight = None
            else:
                self.flight_ticks += 1
        in_bin = bool(abs(d.xpos[self.cube][0]) < 0.19 and abs(d.xpos[self.cube][1] - 1.30) < 0.19 and 0.78 < d.xpos[self.cube][2] < 0.95)
        if in_bin and not self.was_in_bin:  # the cube enters the bin: free, or still in a hand
            self.bin_release, self.bin_pending = (None, True) if hand else (self.release, False)
        if not in_bin:
            self.bin_pending = False
        self.was_in_bin = in_bin

    def strict_truth(self):
        xy = list(self.pelvis_xy)
        box = None
        if xy:
            xs, ys = [p[0] for p in xy], [p[1] for p in xy]
            box = {"x": [round(min(xs), 4), round(max(xs), 4)], "y": [round(min(ys), 4), round(max(ys), 4)], "ticks": len(xy)}
        return {"hand_hold_now_s": round(self.hand_hold, 2), "still_now_s": round(self.still, 2), "pelvis_last_3s": box,
                "cube_in_hand": self.in_hand is not None, "last_release": dict(self.release) if self.release else None,
                "bin_release": dict(self.bin_release) if self.bin_release else None}

    # ---------- sensors ----------
    def obs(self):
        m, d = self.m, self.d
        R = d.xmat[self.pelvis].reshape(3, 3)
        quat = d.xquat[self.pelvis]
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
        yaw = math.atan2(R[1, 0], R[0, 0])
        touch = {s: {f: 0.0 for f in FINGERS} for s in ("left", "right")}
        ff = {"left": 0.0, "right": 0.0}
        cop = {"left": np.zeros(3), "right": np.zeros(3)}
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            for g in (c.geom1, c.geom2):
                if g in self.pads:
                    mujoco.mj_contactForce(m, d, i, f6)
                    s, f = self.pads[g]
                    touch[s][f] += abs(f6[0])
                elif g in self.foot_geoms:
                    mujoco.mj_contactForce(m, d, i, f6)
                    s = self.foot_geoms[g]
                    ff[s] += abs(f6[0])
                    cop[s] += abs(f6[0]) * c.pos
        foot = {}
        for s in ("left", "right"):
            if ff[s] > 1.0:
                p = cop[s] / ff[s] - d.site_xpos[self.sole[s]]
                loc = d.site_xmat[self.sole[s]].reshape(3, 3).T @ p
                foot[s] = {"force_N": round(ff[s], 1), "cop_xy_in_sole": [round(float(loc[0]), 4), round(float(loc[1]), 4)]}
            else:
                foot[s] = {"force_N": 0.0, "cop_xy_in_sole": None}
        nz = self.rng.normal(0, 1, 3)
        return {
            "time": round(d.time, 4),
            "q": [round(float(x), 5) for x in d.qpos[self.qadr]],
            "dq": [round(float(x), 4) for x in d.qvel[self.dadr]],
            "tau": [round(float(x), 3) for x in d.actuator_force],
            "imu": {"quat_wxyz": [round(float(x), 5) for x in quat], "roll": round(roll, 5), "pitch": round(pitch, 5),
                    "gyro": [round(float(x), 4) for x in d.sensor("imu_ang_vel").data],
                    "accel": [round(float(x), 3) for x in d.sensor("imu_lin_acc").data]},
            "foot": foot,
            "touch": {s: {f: round(v, 2) for f, v in touch[s].items()} for s in touch},
            "locomotion": {"on": self.loco, "velocity": list(self.vel)},
            "odometry": {"x": round(float(d.xpos[self.pelvis][0] + 0.005 * nz[0]), 4),
                         "y": round(float(d.xpos[self.pelvis][1] + 0.005 * nz[1]), 4),
                         "yaw": round(yaw + 0.004 * nz[2], 4)},
        }

    def _render_loop(self):
        """The GL context lives in this one thread; requests arrive while the caller holds the lock."""
        r = None
        while True:
            self.rq.get()
            try:
                if r is None:
                    r = mujoco.Renderer(self.m, 480, 640)
                r.update_scene(self.d, camera="head_cam")
                rgb = r.render().copy()
                r.enable_depth_rendering()
                r.update_scene(self.d, camera="head_cam")
                depth = r.render().copy()
                r.disable_depth_rendering()
                self.rout.put((rgb, depth))
            except Exception as e:
                self.rout.put(e)

    def camera(self):
        self.rq.put(1)
        res = self.rout.get()
        if isinstance(res, Exception):
            raise res
        rgb, depth = res
        self.img_n += 1
        self.stats["camera"] += 1
        base = self.img_dir / f"cam_{self.img_n:04d}"
        np.save(str(base) + "_rgb.npy", rgb)
        np.save(str(base) + "_depth.npy", depth.astype(np.float32))
        for p in (str(base) + "_rgb.npy", str(base) + "_depth.npy"):
            os.chmod(p, 0o644)
        return {"rgb": str(base) + "_rgb.npy", "depth": str(base) + "_depth.npy", "time": round(self.d.time, 3)}

    def leaning(self):
        """Robot parts (other than the soles and the hands) touching anything in the scene."""
        m, d = self.m, self.d
        root = m.body_rootid[self.pelvis]
        out = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = m.body_rootid[b1] == root, m.body_rootid[b2] == root
            if r1 == r2:
                continue
            g, other = (c.geom1, c.geom2) if r1 else (c.geom2, c.geom1)
            bn = m.body(m.geom_bodyid[g]).name
            if g in self.foot_geoms or bn[:3] in ("rh_", "lh_"):
                continue
            out.add(f"{bn} on {m.geom(other).name}")
        return sorted(out)

    def truth(self):
        d = self.d
        R = d.xmat[self.pelvis].reshape(3, 3)
        return {"leaning": self.leaning(), "lift_hold_now_s": round(self.hold, 2), "hand_hits": sorted(self.hand_hits),
                "hand_on_furniture_s": round(self.stats.get("hand_furniture_ticks", 0) * TICK, 2),"time": round(d.time, 3), "pelvis": [round(float(x), 4) for x in d.xpos[self.pelvis]],
                "pelvis_up": round(float(R[2, 2]), 4), "pelvis_yaw": round(math.atan2(R[1, 0], R[0, 0]), 4),
                "cube": [round(float(x), 4) for x in d.xpos[self.cube]],
                "cube_bottom_above_table_m": round(float(d.xpos[self.cube][2]) - 0.025 - 1.00, 4),
                "cube_in_bin": bool(abs(d.xpos[self.cube][0]) < 0.19 and abs(d.xpos[self.cube][1] - 1.30) < 0.19 and 0.78 < d.xpos[self.cube][2] < 0.95),
                "fallen_now": self.fallen, "stats": self.stats, "events": self.events[-50:], "scenario": self.scenario,
                "strict": self.strict_truth()}

    # ---------- requests ----------
    def handle(self, r, op=False):
        o = r.get("op")
        with self.lock:
            if o == "info":
                return {"joints": self.jn, "tick": TICK, "kp": self.kp0.tolist(), "kd": self.kd0.tolist(),
                        "tau_max": self.tau_max.tolist(), "lo": self.lo.tolist(), "hi": self.hi.tolist(),
                        "velocity_limits": {"vx": [float(self.walker.cmd_lo[0]), float(self.walker.cmd_hi[0])],
                                            "vy": [float(self.walker.cmd_lo[1]), float(self.walker.cmd_hi[1])],
                                            "wz": [float(self.walker.cmd_lo[2]), float(self.walker.cmd_hi[2])]}}
            if o == "obs":
                return self.obs()
            if o == "step":
                if refused := step_refusal(r, self.walking_policy):   # before anything is applied
                    return {"error": refused}
                if "q" in r:
                    for k, v in r["q"].items():
                        self.q_cmd[self.idx[k]] = float(v)
                if "tau" in r:
                    for k, v in r["tau"].items():
                        self.tau_cmd[self.idx[k]] = float(v)
                if "loco" in r:
                    on = bool(r["loco"])
                    if on and not self.loco:
                        kp, kd = self.kp.copy(), self.kd.copy()
                        kp[self.legs], kd[self.legs] = self.kp0[self.legs], self.kd0[self.legs]
                        self.set_gains(kp, kd)
                        self.walker.reset()
                    if not on and self.loco:   # hand the legs back where they are
                        self.q_cmd[self.legs] = self.d.qpos[self.qadr[self.legs]]
                    self.loco = on
                if "vel" in r:
                    self.vel = tuple(float(x) for x in r["vel"])
                if ("kp" in r or "kd" in r) and self.loco:
                    for k in ("kp", "kd"):
                        r[k] = {n: v for n, v in r.get(k, {}).items() if self.idx[n] not in set(self.legs.tolist())}
                if "kp" in r or "kd" in r:
                    kp, kd = self.kp.copy(), self.kd.copy()
                    for k, v in r.get("kp", {}).items():
                        kp[self.idx[k]] = max(0.0, float(v))
                    for k, v in r.get("kd", {}).items():
                        kd[self.idx[k]] = max(0.0, float(v))
                    self.set_gains(kp, kd)
                n = int(r.get("n", 1))
                for _ in range(n):
                    if self.budget <= 0:
                        return {"error": "This program has used its time budget. End the program; you can continue in the next one."}
                    self.tick()
                    self.budget -= TICK
                return self.obs()
            if o == "camera":
                return self.camera()
            if o == "reset":
                self.reset(count=True)
                return self.obs()
            if not op:
                return {"error": f"unknown request {o!r}"}
            if o == "truth":
                return self.truth()
            if o == "scenario":
                self.stats = {"resets": 0, "falls": 0, "ticks": 0, "camera": 0, "first_fall_t": None, "max_cube_lift": -1.0}
                self.traj, self.events = [], []
                self.reset(r["scenario"], count=False)
                return {"ok": True, "scenario": self.scenario}
            if o == "budget":           # plant/exec_code.py, before every program: the rules of its setup (plant/setups.py)
                self.budget, self.walking_policy = float(r["seconds"]), bool(r.get("walking_policy", False))
                return {"ok": True}
            if o == "dump":
                t = np.array([x[0] for x in self.traj], np.float32)
                q = np.stack([x[1] for x in self.traj]) if self.traj else np.zeros((0, self.m.nq), np.float32)
                np.savez_compressed(r["path"], t=t, qpos=q)
                return {"ok": True, "frames": len(t)}
            if o == "shutdown":
                os._exit(0)
        return {"error": f"unknown request {o!r}"}


def serve(plant, path, op, mode):
    if os.path.exists(path):
        os.unlink(path)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    os.chmod(path, mode)
    s.listen(8)

    def client(conn):
        try:
            while True:
                r = recv(conn)
                if r is None:
                    break
                try:
                    out = plant.handle(r, op)
                except Exception as e:  # report, keep the robot alive
                    out = {"error": f"{type(e).__name__}: {e}"}
                send(conn, out)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()

    while True:
        conn, _ = s.accept()
        threading.Thread(target=client, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--scenario", default="pick")
    ap.add_argument("--seed", type=int, default=0, help="seed of the sensor noise generator (default %(default)s)")
    a = ap.parse_args()
    RUN.mkdir(exist_ok=True)
    os.chmod(RUN, 0o755)
    p = Plant(a.name, a.scenario, a.seed)
    threading.Thread(target=serve, args=(p, str(RUN / f"{a.name}.op.sock"), True, 0o600), daemon=True).start()
    print(f"robot {a.name} ready, scenario {a.scenario}, seed {a.seed}", flush=True)
    serve(p, str(RUN / f"{a.name}.sock"), False, 0o666)
