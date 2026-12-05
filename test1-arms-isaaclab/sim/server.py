"""Lockstep H2 Plus + SHARPA Wave plant for testing LLM-and-Jev control.

The simulator stands in for the real robot. It never plans, never rolls out and never
trains anything: physics only advances when the controller sends ``POST /act``, and the
controller only gets what the real robot could sense (joint encoders, forward kinematics,
a perceived object pose). Between commands physics is paused, so a slow controller
(LLM thinking time) does not change the outcome. Wall time and sim time are logged
separately so we can see how the loop would run at a faster model speed.

Run on the pod:
    cd /srv/IsaacLab && uv run python /srv/work/h2-sharpa-sim/sim/server.py --viz viser
Viewer: viser on :8080. Control API: http on :8765 (see README).
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Lockstep H2 Plus + SHARPA plant.")
parser.add_argument("--api_port", type=int, default=8765)
parser.add_argument("--log_dir", default="/srv/h2sim-results")
parser.add_argument("--vision_noise_m", type=float, default=0.005, help="Std dev of perceived object position.")
parser.add_argument("--scene", choices=["table", "bed"], default="table")
parser.add_argument("--no_pillow", action="store_true", help="bed scene: leave out pillow and pillowcase (faster)")
parser.add_argument("--hand_start", choices=["pinch", "relaxed"], default="pinch",
                    help="pinch: NVIDIA's open-pinch finger pose; relaxed: a neutral, slightly curled open hand")
add_launcher_args(parser)
parser.set_defaults(visualizer=["viser"])
args_cli = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402
from isaaclab_newton.sim.schemas import NewtonArticulationCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.visualizers import VisualizerCfg  # noqa: E402

# Manufacturer model (Unitree, BSD-3), the same file NVIDIA's Isaac Lab tablecloth example pins.
H2_PLUS_USD = (
    "https://media.githubusercontent.com/media/unitreerobotics/unitree_model/"
    "b6a8942b0803b6c137e58cef12beb4b03e4a2fa7/H2_Plus/H2_with_sharpa.usd"
)

PHYSICS_DT = 1.0 / 400.0
RENDER_EVERY = 13  # viewer refresh while moving: ~30 Hz
DECIMATION = 1  # physics substeps per control step
if args_cli.scene == "bed":  # cloth needs VBD at small steps (NVIDIA's tablecloth example: 60 Hz x 16)
    PHYSICS_DT = 1.0 / 960.0
    DECIMATION = 16  # one control/render frame = 16 physics substeps run on the GPU in one call
    RENDER_EVERY = 2  # frames: 30 Hz video
CONTROL_DT = PHYSICS_DT * DECIMATION
# Stance and table height calibrated by NVIDIA for the fixed-pelvis H2 Plus (tablecloth example).
PELVIS_POS = (-0.80, 0.0, 0.9297120821774005)
TABLE_TOP_Z = 1.0352
TABLE_SIZE = (0.48, 0.84, 0.04)
TABLE_CENTER_X = 0.04
CUBE_SIZE = 0.05
CUBE_START = (-0.06, -0.15, TABLE_TOP_Z + 0.5 * CUBE_SIZE + 0.002)

# NVIDIA's measured open/parked SHARPA finger pose (tablecloth example): fingertips clear the table.
FINGERS_START = {
    "left_thumb_CMC_FE": 1.830179924964905, "left_thumb_CMC_AA": 0.15654811978340155,
    "left_thumb_MCP_FE": -0.49359992146492004, "left_thumb_MCP_AA": 0.06805907756090157, "left_thumb_IP": 0.03,
    "left_index_MCP_FE": 0.9650716781616211, "left_index_MCP_AA": 0.30174076557159424,
    "left_index_PIP": 0.5233824253082275, "left_index_DIP": 0.03,
    "right_thumb_CMC_FE": 1.8180701351165771, "right_thumb_CMC_AA": 0.1360364687442781,
    "right_thumb_MCP_FE": -0.49359992146492004, "right_thumb_MCP_AA": 0.07434246167540544, "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.9501051306724548, "right_index_MCP_AA": 0.2907813787460327,
    "right_index_PIP": 0.5469146966934204, "right_index_DIP": 0.03,
    "left_middle_MCP_FE": 0.5188307166099548, "left_middle_MCP_AA": 0.30825042724609375,
    "left_middle_PIP": 1.3207045793533325, "left_middle_DIP": 1.3419662714004517,
    "right_middle_MCP_FE": 0.4482609033584595, "right_middle_MCP_AA": 0.30533933639526367,
    "right_middle_PIP": 1.3855232000350952, "right_middle_DIP": 1.3496774435043335,
    "(left|right)_(ring|pinky)_MCP_FE": 0.1, "(left|right)_(ring|pinky)_MCP_AA": 0.3,
    "(left|right)_ring_PIP": 1.55, "(left|right)_(ring|pinky)_DIP": 1.2,
    "left_pinky_PIP": 1.63, "right_pinky_PIP": 1.55, "(left|right)_pinky_CMC": 0.1,
}

FINGERS_RELAXED = {
    "(left|right)_(index|middle|ring|pinky)_MCP_FE": 0.25, "(left|right)_(index|middle|ring|pinky)_MCP_AA": 0.0,
    "(left|right)_(index|middle|ring|pinky)_PIP": 0.35, "(left|right)_(index|middle|ring|pinky)_DIP": 0.25,
    "(left|right)_pinky_CMC": 0.05, "(left|right)_thumb_CMC_FE": 0.9, "(left|right)_thumb_CMC_AA": 0.0,
    "(left|right)_thumb_MCP_FE": 0.1, "(left|right)_thumb_MCP_AA": 0.0, "(left|right)_thumb_IP": 0.15,
}
if args_cli.hand_start == "relaxed":
    FINGERS_START = FINGERS_RELAXED

STANCE = {
    "waist_(roll|yaw)_joint": 0.0,
    "head_.*": 0.0,
    "waist_pitch_joint": 0.35,
    "(left|right)_hip_pitch_joint": -0.5,
    "(left|right)_hip_roll_joint": 0.0,
    "(left|right)_hip_yaw_joint": 0.0,
    "(left|right)_knee_joint": 1.0,
    "(left|right)_ankle_pitch_joint": -0.5702976584434509,
    "left_ankle_roll_joint": 0.06301647424697876,
    "right_ankle_roll_joint": -0.06301647424697876,
    "left_shoulder_pitch_joint": 0.0324070528,
    "left_shoulder_roll_joint": -0.1293495595,
    "left_shoulder_yaw_joint": 0.3300454915,
    "left_elbow_joint": -0.4972611964,
    "left_wrist_roll_joint": -1.3867278099,
    "left_wrist_pitch_joint": 0.3297203779,
    "left_wrist_yaw_joint": 0.8414497375,
    "right_shoulder_pitch_joint": 0.0907456726,
    "right_shoulder_roll_joint": -0.2215068787,
    "right_shoulder_yaw_joint": -0.0401092954,
    "right_elbow_joint": -0.4736894071,
    "right_wrist_roll_joint": 1.5572344065,
    "right_wrist_pitch_joint": -0.0186706446,
    "right_wrist_yaw_joint": -0.8570303917,
    **FINGERS_START,
}


@configclass
class PlantSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=H2_PLUS_USD,
            make_uninstanceable=True,
            fix_root_link=True,
            articulation_props={"/pelvis": [NewtonArticulationCfg(self_collision_enabled=False)]},
            rigid_props={"/pelvis": [UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]},
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=PELVIS_POS, joint_pos=STANCE),
        # Gains follow Isaac Lab's G1 + dexterous-hand config (stable on MuJoCo Warp), not the
        # VBD-tuned tablecloth values, which blow up under MJWarp.
        actuators={
            "body": ImplicitActuatorCfg(
                joint_names_expr=[r"(left|right)_(hip|knee|ankle|shoulder|elbow)_.*", r"(waist|head)_.*"],
                stiffness=3000.0,
                damping=100.0,
                armature=0.03,
            ),
            "wrists": ImplicitActuatorCfg(
                joint_names_expr=[r"(left|right)_wrist_.*"], stiffness=300.0, damping=10.0, armature=0.01
            ),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=[r"(left|right)_(thumb|index|middle|ring|pinky)_.*"],
                stiffness=10.0,
                damping=0.2,
                armature=0.001,
            ),
        },
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.30)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_CENTER_X, 0.0, TABLE_TOP_Z - 0.5 * TABLE_SIZE[2])),
    )
    touch_pads = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/right_(thumb|index|middle|ring|pinky)_DP",
                                  update_period=0.0, history_length=0)
    touch_palm = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/right_hand_C_MC", update_period=0.0, history_length=0)
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3,
            rigid_props=UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.08),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.45, 0.05)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_START),
    )


import sys as _sys  # noqa: E402

_sys.path.insert(0, str(Path(__file__).parent))
import bed as BEDMOD  # noqa: E402
import cloth_grip as GRIP  # noqa: E402

BEDMOD.WITH_PILLOW = not args_cli.no_pillow

BED_STANCE = {
    **{k: v for k, v in STANCE.items() if not k.startswith(("waist_pitch", "(left|right)_hip_pitch", "(left|right)_knee",
                                                            "(left|right)_ankle_pitch"))},
    "waist_pitch_joint": 0.50,
    "(left|right)_hip_pitch_joint": -1.00,
    "(left|right)_knee_joint": 1.90,
    "(left|right)_ankle_pitch_joint": -0.90,
}


@configclass
class BedSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=H2_PLUS_USD, make_uninstanceable=True, fix_root_link=True,
            articulation_props={"/pelvis": [NewtonArticulationCfg(self_collision_enabled=False)]},
            rigid_props={"/pelvis": [UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]},
            collision_props=GRIP.collision(),
            physics_material=GRIP.material(friction=0.50, contact_stiffness=1.0e3, contact_damping=1.0e-2),
        ),
        # Standing at the foot end of the bed, facing the duvet cover's opening (+y). Quaternion is xyzw.
        init_state=ArticulationCfg.InitialStateCfg(pos=(BEDMOD.BED_CX, -1.0 - 0.40, 0.66),
                                                   rot=(0.0, 0.0, 0.70710678, 0.70710678), joint_pos=BED_STANCE),
        # VBD-tuned gains from NVIDIA's tablecloth example with this robot.
        actuators={
            "body": ImplicitActuatorCfg(
                joint_names_expr=[r"(left|right)_(hip|knee|ankle|shoulder|elbow)_.*", r"(waist|head)_.*"],
                stiffness=5.0e5, damping=1.5e3),
            "wrists": ImplicitActuatorCfg(joint_names_expr=[r"(left|right)_wrist_.*"], stiffness=5.0e4, damping=1.0e2),
            "fingers": ImplicitActuatorCfg(joint_names_expr=[r"(left|right)_(thumb|index|middle|ring|pinky)_.*"],
                                           stiffness=4.0e3, damping=1.0),
        },
    )
    mattress = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Mattress",
        spawn=sim_utils.CuboidCfg(
            size=(*BEDMOD.BED["size"], BEDMOD.BED["mattress_thickness"]),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.90))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(BEDMOD.BED_CX, 0.0, BEDMOD.BED["mattress_top_z"]
                                                     - 0.5 * BEDMOD.BED["mattress_thickness"])),
    )
    bed_base = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BedBase",
        spawn=sim_utils.CuboidCfg(
            size=(*BEDMOD.BED["size"], BEDMOD.BED["mattress_top_z"] - BEDMOD.BED["mattress_thickness"]),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.33, 0.32))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(BEDMOD.BED_CX, 0.0, 0.5 * (BEDMOD.BED["mattress_top_z"]
                                                                               - BEDMOD.BED["mattress_thickness"]))),
    )


class Job:
    def __init__(self, kind: str, payload: dict):
        self.kind, self.payload = kind, payload
        self.done = threading.Event()
        self.result: dict | None = None


JOBS: queue.Queue[Job] = queue.Queue()
BED_RANGES: dict = {}


class Handler(BaseHTTPRequestHandler):
    def _submit(self, kind: str, payload: dict) -> None:
        job = Job(kind, payload)
        JOBS.put(job)
        job.done.wait()
        body = json.dumps(job.result).encode()
        self.send_response(200 if "error" not in job.result else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        self._submit(self.path.strip("/").split("?")[0] or "obs", {})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self._submit(self.path.strip("/"), payload)

    def log_message(self, *args):  # keep the console for sim output
        pass


class Plant:
    def __init__(self, sim, scene):
        self.sim, self.scene = sim, scene
        self.robot = scene["robot"]
        self.cube = scene["cube"] if args_cli.scene == "table" else None
        self.bed_ranges = BED_RANGES
        self.particles0 = None
        self.joint_names = list(self.robot.joint_names)
        self.body_names = list(self.robot.body_names)
        self.lower, self.upper = self._limits()
        self.target = self.robot.data.default_joint_pos.torch.clone()
        self.sim_time = 0.0
        self.step_count = 0
        self.last_reply_wall = time.time()
        self.rng = np.random.default_rng(0)
        log_dir = Path(args_cli.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(log_dir / f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl", "a", buffering=1)
        self.recorder = None  # ffmpeg process while recording
        self.motions = {}  # segmented motion id -> (start, goal) targets
        self.gl = next((v for v in sim.visualizers if "gl" in str(getattr(v.cfg.backend, "visualizer_type", "")).lower()), None)
        for v in sim.visualizers:  # draw cloth as surfaces, not particle dots
            viewer = getattr(v, "_viewer", None)
            if viewer is not None and hasattr(viewer, "show_particles"):
                viewer.show_particles = False
        tracked = [f"{s}_hand_C_MC" for s in ("left", "right")]
        tracked += [f"{s}_{f}_DP" for s in ("left", "right") for f in ("thumb", "index", "middle", "ring", "pinky")]
        tracked += ["pelvis", "torso_link", "head_pitch_link", "left_elbow_link", "right_elbow_link",
                    "left_wrist_yaw_link", "right_wrist_yaw_link"]
        self.tracked = {n: self.body_names.index(n) for n in tracked if n in self.body_names}

    def _limits(self):
        lim = self.robot.data.joint_pos_limits.torch[0].cpu().numpy()
        return lim[:, 0], lim[:, 1]

    def info(self) -> dict:
        return {
            "joint_names": self.joint_names,
            "joint_lower": [round(float(v), 4) for v in self.lower],
            "joint_upper": [round(float(v), 4) for v in self.upper],
            "body_names": self.body_names,
            "tracked_bodies": list(self.tracked),
            "physics_dt": PHYSICS_DT,
            "table": {"top_z": TABLE_TOP_Z, "center_x": TABLE_CENTER_X, "size_xy": TABLE_SIZE[:2]},
            "frame": "world: +x forward from the robot, +y to the robot's left, +z up; metres",
        }

    def obs(self) -> dict:
        q = self.robot.data.joint_pos.torch[0].cpu().numpy()
        poses = self.robot.data.body_link_pose_w.torch[0].cpu().numpy()
        bodies = poses[:, :3]
        perceived = self._perceived()
        err = np.abs(self.target[0].cpu().numpy() - q)
        lag = {f: round(float(max(err[i] for i, n in enumerate(self.joint_names) if n.startswith(f"right_{f}_"))), 4)
               for f in ("thumb", "index", "middle", "ring", "pinky")}
        arm = [i for i, n in enumerate(self.joint_names) if re.match(r"(left|right)_(shoulder|elbow|wrist)", n)]
        return {
            "sim_time": round(self.sim_time, 4),
            "arm_tracking_error_max_rad": round(float(err[arm].max()), 4),
            "base_pose_xyzw": [round(float(x), 5) for x in poses[self.body_names.index("pelvis")]],
            "right_finger_lag_rad": lag,
            "right_hand_touch_N": self._touch(),
            "joint_pos": {n: round(float(v), 4) for n, v in zip(self.joint_names, q)},
            "bodies": {n: [round(float(x), 4) for x in bodies[i]] for n, i in self.tracked.items()},
            "hand_quat_xyzw": {n: [round(float(x), 4) for x in poses[i, 3:7]] for n, i in self.tracked.items()
                               if n.endswith("hand_C_MC")},
            "perceived_objects": perceived,
        }

    def _touch(self) -> dict | None:
        """Contact force magnitude on each right fingertip pad and the palm (the SHARPA hand's touch sensing)."""
        out = {}
        for key in ("touch_pads", "touch_palm"):
            try:
                sensor = self.scene[key]
            except KeyError:
                return None
            forces = sensor.data.net_forces_w.torch[0].cpu().numpy()
            for name, f in zip(sensor.body_names, forces):
                out[name.replace("right_", "").replace("_DP", "").replace("hand_C_MC", "palm")] = round(float(np.linalg.norm(f)), 3)
        return out

    def _particles(self) -> np.ndarray:
        return self.sim.backend_manager.backend.state_0.particle_q.numpy()

    def _perceived(self) -> dict:
        if self.cube is not None:
            cube = self.cube.data.root_pos_w.torch[0].cpu().numpy()
            seen = cube + self.rng.normal(0.0, args_cli.vision_noise_m, 3)
            return {"orange_cube": {"position": [round(float(x), 4) for x in seen], "size_m": CUBE_SIZE,
                                    "source": "vision estimate (noisy)"}}
        q = self._particles()
        out = {"bedding_landmarks": BEDMOD.landmark_points(q, self.landmarks, self.rng, 0.003),
               "bedding_extent": BEDMOD.landmarks(q, self.bed_ranges),
               "note": "landmarks are tracked cloth points seen by vision (noise about 3 mm)"}
        return out

    def model(self) -> dict:
        """Static kinematic model (joint frames and axes) of the loaded robot; no dynamics."""
        import newton  # noqa: PLC0415

        m = self.sim.backend_manager.backend.model
        bl = [str(x).split("/")[-1] for x in m.body_label]
        jl = [str(x).split("/")[-1] for x in m.joint_label]
        jt, jp, jc = m.joint_type.numpy(), m.joint_parent.numpy(), m.joint_child.numpy()
        xp, xc, ax = m.joint_X_p.numpy(), m.joint_X_c.numpy(), m.joint_axis.numpy()
        qs, qds = m.joint_q_start.numpy(), m.joint_qd_start.numpy()
        lo, hi = m.joint_limit_lower.numpy(), m.joint_limit_upper.numpy()
        joints = []
        for j in range(len(jl)):
            d0 = int(qds[j])
            joints.append({
                "name": jl[j], "type": newton.JointType(int(jt[j])).name,
                "parent": bl[jp[j]] if jp[j] >= 0 else "world", "child": bl[jc[j]],
                "X_p": [float(v) for v in xp[j]], "X_c": [float(v) for v in xc[j]],
                "axis": [float(v) for v in ax[d0]] if int(qds[j + 1]) > d0 else None,
                "limits": [float(lo[d0]), float(hi[d0])] if int(qds[j + 1]) > d0 else None,
            })
        return {"transform_layout": "p(x,y,z) + quat(x,y,z,w)", "joints": joints}

    def _frame(self) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(self.gl.render_rgb_array())[..., :3], dtype=np.uint8)

    def _capture(self) -> None:
        self.recorder.stdin.write(self._frame().tobytes())

    def record(self, payload: dict) -> dict:
        """POST /record {"action": "start", "name": "..."} or {"action": "stop"}; mp4 in the log dir."""
        import subprocess  # noqa: PLC0415

        if self.gl is None:
            return {"error": "no GL visualizer running; start the plant with --viz viser,newton_gl"}
        if payload.get("action") == "start":
            if self.recorder is not None:
                self.record({"action": "stop"})
            self.recording_path = str(Path(args_cli.log_dir) / f"{payload.get('name', 'clip')}.mp4")
            frame = self._frame()
            h, w = frame.shape[:2]
            fps = round(1.0 / (CONTROL_DT * RENDER_EVERY), 2)
            self.recorder = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                 self.recording_path], stdin=subprocess.PIPE)
            self.recorder.stdin.write(frame.tobytes())
            return {"recording": self.recording_path, "size": [w, h], "fps": fps}
        if self.recorder is None:
            return {"saved": None}
        self.recorder.stdin.close()
        self.recorder.wait()
        self.recorder = None
        return {"saved": self.recording_path}

    def truth(self) -> dict:
        """Ground truth for the benchmark referee only; the robot SDK never exposes this."""
        if self.cube is None:
            q = self._particles()
            return {"sim_time": round(self.sim_time, 4), "cover_on_duvet": BEDMOD.cover_on_duvet(q, self.bed_ranges),
                    "landmarks_true": BEDMOD.landmark_points(q, self.landmarks),
                    "extent": BEDMOD.landmarks(q, self.bed_ranges)}
        cube = self.cube.data.root_pos_w.torch[0].cpu().numpy()
        return {"sim_time": round(self.sim_time, 4), "cube_true": [round(float(x), 4) for x in cube],
                "cube_bottom_above_table_m": round(float(cube[2] - 0.5 * CUBE_SIZE - TABLE_TOP_Z), 4)}

    def walk(self, payload: dict) -> dict:
        """Move the robot's base to (x, y, yaw) over ``duration`` s, holding the joint targets.

        This stands in for the H2's own walking controller: the AI decides where to stand; balance and
        stepping are not simulated (the pelvis is fixed while the arms and hands work).
        """
        r = self.robot
        start = r.data.root_pose_w.torch.clone() if hasattr(r.data, "root_pose_w") else None
        if start is None:
            return {"error": "root pose not available"}
        x, y = float(payload["x"]), float(payload["y"])
        if args_cli.scene == "bed":  # do not walk through the bed: keep the pelvis 0.30 m outside its footprint
            bx0, bx1 = BEDMOD.BED["near_edge_x"] - 0.30, BEDMOD.BED["near_edge_x"] + BEDMOD.BED["size"][0] + 0.30
            by0, by1 = -BEDMOD.BED["size"][1] / 2 - 0.30, BEDMOD.BED["size"][1] / 2 + 0.30
            if bx0 < x < bx1 and by0 < y < by1:
                return {"error": f"walk target ({x:.2f}, {y:.2f}) is too close to the bed; the pelvis must stay outside "
                                 f"x {bx0:.2f}..{bx1:.2f} or y {by0:.2f}..{by1:.2f}"}
        yaw = float(payload.get("yaw", math.atan2(2 * start[0, 6].item() * start[0, 5].item(), 1 - 2 * start[0, 5].item() ** 2)))
        goal = start.clone()
        goal[0, 0], goal[0, 1] = x, y
        goal[0, 3], goal[0, 4], goal[0, 5], goal[0, 6] = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
        duration = max(0.5, float(payload.get("duration", 2.0)))
        steps = max(1, round(duration / CONTROL_DT))
        q0 = start[0, 3:7].cpu().numpy()
        q1 = goal[0, 3:7].cpu().numpy()
        if np.dot(q0, q1) < 0:
            q1 = -q1
        for k in range(1, steps + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * k / steps)
            pose = start.clone()
            pose[0, :3] = start[0, :3] + (goal[0, :3] - start[0, :3]) * a
            qq = (1 - a) * q0 + a * q1
            pose[0, 3:7] = torch.tensor(qq / np.linalg.norm(qq), dtype=pose.dtype, device=pose.device)
            r.write_root_pose_to_sim_index(root_pose=pose)
            r.set_joint_position_target_index(target=self.target)
            self.scene.write_data_to_sim()
            render = k % RENDER_EVERY == 0 or k == steps
            self.sim.step(render=render)
            if render and self.recorder is not None:
                self._capture()
            self.scene.update(CONTROL_DT)
            self.sim_time += CONTROL_DT
        return self.obs()

    def reset(self) -> dict:
        """Start a new trial: robot back to the stance, cube back on the table (logged)."""
        r, c = self.robot, self.cube
        r.write_joint_state_to_sim_index(position=r.data.default_joint_pos.warp, velocity=r.data.default_joint_vel.warp)
        if c is not None:
            pose = c.data.default_root_pose.torch.clone()
            pose[:, :3] += self.scene.env_origins
            c.write_root_pose_to_sim_index(root_pose=pose)
            c.write_root_velocity_to_sim_index(root_velocity=c.data.default_root_vel.torch.clone())
        elif self.particles0 is not None:  # bedding back to its starting layout
            be = self.sim.backend_manager.backend
            for st in (be.state_0, getattr(be, "state_1", None)):
                if st is not None:
                    st.particle_q.assign(self.particles0)
                    st.particle_qd.zero_()
        self.target = r.data.default_joint_pos.torch.clone()
        self.scene.write_data_to_sim()
        self.sim.forward()
        return self.act({"targets": {}, "duration": 0.5})

    def act(self, payload: dict) -> dict:
        """Move to joint targets over ``duration`` s along one smooth (cosine) profile.

        Optional ``segment: {"id": str, "from": f0, "to": f1}`` runs only the part of that motion
        between progress fractions f0 and f1. The first segment (from 0) fixes the start and goal;
        later segments continue the same profile, so a watchdog can check between slices and stop
        a move without changing how it looks.
        """
        targets = payload.get("targets", {})
        duration = float(payload.get("duration", 1.0))
        seg = payload.get("segment")
        unknown = [n for n in targets if n not in self.joint_names]
        if unknown:
            return {"error": f"unknown joints: {unknown}"}
        if seg and float(seg.get("from", 0.0)) > 0.0 and seg.get("id") in self.motions:
            start, goal = self.motions[seg["id"]]
        else:
            start = self.target.clone()
            goal = start.clone()
            for name, value in targets.items():
                i = self.joint_names.index(name)
                goal[0, i] = float(np.clip(value, self.lower[i], self.upper[i]))
            if seg:
                self.motions = {seg["id"]: (start, goal)}
        f0, f1 = (float(seg.get("from", 0.0)), float(seg.get("to", 1.0))) if seg else (0.0, 1.0)
        total = max(1, round(duration / CONTROL_DT))
        k0, k1 = round(f0 * total), max(round(f0 * total) + 1, round(f1 * total))
        for k in range(k0 + 1, k1 + 1):
            a = k / total
            self.target = start + (goal - start) * (0.5 - 0.5 * math.cos(math.pi * a))
            self.robot.set_joint_position_target_index(target=self.target)
            self.scene.write_data_to_sim()
            render = k % RENDER_EVERY == 0 or k == k1
            self.sim.step(render=render)
            if render and self.recorder is not None:
                self._capture()
            self.scene.update(CONTROL_DT)
            self.sim_time += CONTROL_DT
            self.step_count += 1
        return self.obs()

    def handle(self, job: Job) -> dict:
        wall = time.time()
        think = wall - self.last_reply_wall
        try:
            if job.kind == "info":
                result = self.info()
            elif job.kind == "obs":
                result = self.obs()
            elif job.kind == "act":
                result = self.act(job.payload)
            elif job.kind == "model":
                result = self.model()
            elif job.kind == "reset":
                result = self.reset()
            elif job.kind == "walk":
                result = self.walk(job.payload)
            elif job.kind == "truth":
                result = self.truth()
            elif job.kind == "record":
                result = self.record(job.payload)
            else:
                result = {"error": f"unknown endpoint {job.kind}; use GET /info, /obs, /model, POST /act, /reset"}
        except Exception as exc:  # report to the controller instead of killing the plant
            result = {"error": f"{type(exc).__name__}: {exc}"}
        self.last_reply_wall = time.time()
        self.log.write(json.dumps({
            "wall": round(wall, 3), "controller_think_s": round(think, 3), "kind": job.kind,
            "payload": job.payload, "sim_time": round(self.sim_time, 4),
            "exec_wall_s": round(self.last_reply_wall - wall, 3),
            "cube": result.get("perceived_objects", {}).get("orange_cube", {}).get("position") if isinstance(result, dict) else None,
            "error": result.get("error") if isinstance(result, dict) else None,
        }) + "\n")
        return result


def physics_cfg():
    if args_cli.scene == "table":
        return NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=600, nconmax=400, iterations=50, ls_iterations=25,
                                                    cone="elliptic", impratio=10.0, integrator="implicitfast"))
    from isaaclab_newton.physics import (  # noqa: PLC0415
        NewtonCollisionPipelineCfg, NewtonShapeCfg, NewtonSoftContactCfg, VBDSolverCfg)

    # Settings follow NVIDIA's tablecloth example (VBD with this robot and cloth), plus cloth self-contact
    # so the duvet stays inside its cover and the pillow inside its case.
    return NewtonCfg(
        num_substeps=1, collision_decimation=0,
        default_shape_cfg=NewtonShapeCfg(gap=0.001, ke=1.0e4, kd=1.0e1, mu=0.35),
        soft_contact_cfg=NewtonSoftContactCfg(soft_contact_ke=1.0e3, soft_contact_kd=1.0e-2, soft_contact_mu=0.4),
        collision_cfg=NewtonCollisionPipelineCfg(broad_phase="sap", soft_contact_max=400_000, soft_contact_margin=0.008,
                                                 enable_rigid_soft_full_surface_contact=True),
        solver_cfg=VBDSolverCfg(iterations=10, friction_epsilon=1.0e-3, rigid_compliant_alm=True,
                                rigid_joint_linear_ke=1.0e7, rigid_joint_angular_ke=1.0e6,
                                rigid_body_contact_buffer_size=512, rigid_body_particle_contact_buffer_size=32768,
                                particle_enable_self_contact=True, particle_self_contact_radius=0.005,
                                particle_self_contact_margin=0.006),
    )


def main() -> None:
    bed = args_cli.scene == "bed"
    sim_cfg = sim_utils.SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=1,
        physics=physics_cfg(),
        visualizer_cfgs=VisualizerCfg(eye=(0.9, -1.7, 1.8), lookat=(-0.35, 0.0, 1.0)),
    )
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene_cfg = (BedSceneCfg if bed else PlantSceneCfg)(num_envs=1, env_spacing=4.0)
        scene_cfg.robot.spawn.usd_path = retrieve_file_path(H2_PLUS_USD)
        if bed:
            from functools import partial  # noqa: PLC0415

            from isaaclab_newton.cloner import newton_builder_world_hook  # noqa: PLC0415

            from isaaclab import cloner  # noqa: PLC0415
            from isaaclab.scene import InteractiveScene  # noqa: PLC0415
            from isaaclab.utils import clone  # noqa: PLC0415

            # Same construction order as NVIDIA's H2 Plus + cloth example: spawn env 0, add the hand-cloth
            # contact setup to the stage, then replicate with a builder hook that cooks hand SDFs and adds cloth.
            scene = InteractiveScene(InteractiveSceneCfg(num_envs=1, env_spacing=4.0))
            cfgs = {k: clone(getattr(scene_cfg, k)) for k in ("robot", "mattress", "bed_base")}
            plan = cloner.clone_plan_from_env_0(scene.cfg.clone_cfg, cfgs.values(), 1, 4.0,
                                                positions=np.zeros((1, 3), dtype=np.float32))
            scene.articulations["robot"] = instantiate(cfgs["robot"])
            GRIP.configure_h2_contacts(f"{scene.env_prim_paths[0]}/Robot", scene.stage, cloth_friction=0.4)
            scene.extras["mattress"] = instantiate(cfgs["mattress"])
            scene.extras["bed_base"] = instantiate(cfgs["bed_base"])
            scene.extras["ground"] = instantiate(scene_cfg.ground)
            scene.extras["light"] = instantiate(scene_cfg.light)
            grip = partial(GRIP.prepare_contacts, device=sim.device, mesh_sdf_cache={})

            def hook(builder, world_index, world_position, world_quaternion):
                grip(builder, world_index)
                BEDMOD.add_bedding(builder, world_position, BED_RANGES)

            with newton_builder_world_hook(hook):
                cloner.replicate(plan)
            sim.reset()
            robot = scene["robot"]
            robot.write_joint_state_to_sim_index(position=robot.data.default_joint_pos.warp,
                                                 velocity=robot.data.default_joint_vel.warp)
            sim.forward()
            if DECIMATION > 1:
                sim.backend_manager.set_decimation(DECIMATION)
            print("BEDDING", {k: v[1] - v[0] for k, v in BED_RANGES.items()}, flush=True)
            sim.set_camera_view(eye=[2.2, -2.6, 1.9], target=[0.15, -0.5, 0.55])
        else:
            scene = instantiate(scene_cfg)
            sim.reset()
            sim.set_camera_view(eye=[0.55, -1.25, 1.55], target=[-0.30, -0.08, 1.05])  # close view of hands and table
        plant = Plant(sim, scene)
        if bed:  # landmarks from the clean starting layout; the reset state is taken after settling
            plant.landmarks = BEDMOD.pick_landmarks(plant._particles(), BED_RANGES)
        # Settle: hold the stance so objects come to rest (the cube on the table, the bedding on the bed).
        plant.act({"targets": {}, "duration": 8.0 if bed else 1.0})
        if bed:
            plant.particles0 = plant._particles().copy()
        server = ThreadingHTTPServer(("0.0.0.0", args_cli.api_port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"PLANT_READY joints={len(plant.joint_names)} bodies={len(plant.body_names)} api=:{args_cli.api_port}",
              flush=True)
        while sim.is_running():
            try:
                job = JOBS.get(timeout=0.1)
            except queue.Empty:
                sim.render()  # physics stays paused while the controller thinks
                continue
            job.result = plant.handle(job)
            job.done.set()


if __name__ == "__main__":
    main()
