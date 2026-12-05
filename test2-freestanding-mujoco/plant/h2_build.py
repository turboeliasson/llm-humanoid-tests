"""Build the H2 Plus + two Sharpa Wave hands + sorting scene as one MuJoCo model.

Sources (vendor/, unmodified):
  - unitree_rl_mjlab/src/assets/robots/unitree_h2/xmls/h2.xml   (body, foot contacts)
  - sharpa-urdf-usd-xml/wave_01/{left,right}_sharpa_wave/*.xml  (22-DoF hands, vendor-tuned)
  - unitree_ros/robots/h2_plus/H2_Plus.urdf                      (hand mounting transform, head joints)
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "vendor"
H2_XML = V / "unitree_rl_mjlab/src/assets/robots/unitree_h2/xmls/h2.xml"
HAND_XML = {
    "right": V / "sharpa-urdf-usd-xml/wave_01/right_sharpa_wave/right_sharpa_wave.xml",
    "left": V / "sharpa-urdf-usd-xml/wave_01/left_sharpa_wave/left_sharpa_wave.xml",
}
# fixed joint wrist_yaw_link -> hand base, from H2_Plus.urdf (xyz, rpy)
HAND_MOUNT = {
    "right": ((0.05824125, 0.0, -0.00017221), (1.57, 0.0, 1.57)),
    "left": ((0.05771524, 0.0, -0.00014865), (1.57, 3.1416, 1.57)),
}
# (kp, kd, effort) from unitree_rl_mjlab h2_constants.py
GAINS = [
    (("hip_pitch", "hip_roll", "hip_yaw", "knee"), (200.0, 4.0, 360.0)),
    (("ankle_roll",), (40.0, 2.0, 19.0)),
    (("ankle_pitch",), (40.0, 2.0, 66.0)),
    # upper body: stiffer than the mjlab RL defaults (150/3, 40/2, 20/1), which let a 2 kg hand sway for seconds
    (("waist_",), (400.0, 40.0, 120.0)),
    (("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"), (300.0, 25.0, 54.0)),
    (("wrist_pitch", "wrist_yaw"), (60.0, 3.0, 25.0)),
    (("head_",), (20.0, 1.0, 10.0)),
]
HOME = {
    "left_hip_pitch_joint": -0.25, "right_hip_pitch_joint": -0.25,
    "left_knee_joint": 0.5, "right_knee_joint": 0.5,
    "left_ankle_pitch_joint": -0.25, "right_ankle_pitch_joint": -0.25,
    "left_shoulder_pitch_joint": 0.35, "right_shoulder_pitch_joint": 0.35,
    "left_elbow_joint": 0.87, "right_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18, "right_shoulder_roll_joint": -0.18,
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# ---- scene layout (world frame: robot starts at origin facing +x) ----
TABLE_Z = 1.00            # table top height (bar height: the H2 is 1.8 m tall)
TABLE_C = (0.60, 0.0)     # table centre
TABLE_HALF = (0.30, 0.40)
PILE_C = (0.43, 0.0)      # where the blocks are dropped
BIN_Y = 1.30              # bins sit at y = +-BIN_Y on their own stands
BIN_X = 0.0
BIN_Z = 0.95              # stand top height (bin floor)
BIN_HALF = 0.15           # inner half width
BIN_WALL_H = 0.07
BRICK = (0.016, 0.016, 0.0096)   # 2x2 Duplo half sizes (31.8 x 31.8 x 19.2 mm)
TRI_SIDE = 0.045
COLORS = {
    "red": (0.86, 0.10, 0.12, 1), "blue": (0.10, 0.33, 0.80, 1),
    "yellow": (0.98, 0.80, 0.08, 1), "green": (0.13, 0.62, 0.25, 1),
}


def rpy_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def gains_for(jname):
    for keys, g in GAINS:
        if any(k in jname for k in keys):
            return g
    raise KeyError(jname)


def _robot_spec(fixed_base: bool, puppet: bool = False):
    spec = mujoco.MjSpec.from_file(str(H2_XML))
    for side in ("left", "right"):
        g = spec.geom(f"{side}_hand_collision")
        if g is not None:
            spec.delete(g)
    # head joints are fixed in the mjlab model; the real H2 has pitch + yaw
    hp, hy = spec.body("head_pitch_link"), spec.body("head_yaw_link")
    hp.add_joint(name="head_pitch_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[-0.6, 0.9], armature=0.01)
    hy.add_joint(name="head_yaw_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[-1.2, 1.2], armature=0.01)
    # head camera, tilted 35 deg down from the head's forward axis
    t = math.radians(35)
    hy.add_camera(name="head_cam", pos=[0.105, 0, 0.03], fovy=62,
                  xyaxes=[0, -1, 0, math.sin(t), 0, math.cos(t)])
    if fixed_base:
        spec.delete(spec.joint("floating_base_joint"))
    if puppet:   # development stand-in for the walking policy: the pelvis is carried by an invisible handle
        spec.worldbody.add_body(name="puppet", mocap=True, pos=[0, 0, 1.03])
        e = spec.add_equality(name="puppet_weld", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="puppet", name2="pelvis")
        e.solref = [0.004, 1.0]
        e.solimp = [0.99, 0.999, 0.001, 0.5, 2]
    # hands
    for side in ("right", "left"):
        hand = mujoco.MjSpec.from_file(str(HAND_XML[side]))
        pos, rpy = HAND_MOUNT[side]
        fr = spec.body(f"{side}_wrist_yaw_link").add_frame(pos=list(pos), quat=rpy_quat(*rpy))
        spec.attach(hand, frame=fr, prefix=f"{side[0]}h_")
    return spec


def _add_body_actuators(spec):
    for j in spec.joints:
        n = j.name
        if not n.endswith("_joint") or n == "floating_base_joint":
            continue
        kp, kd, eff = gains_for(n)
        j.armature = 0.01
        a = spec.add_actuator(name=n.replace("_joint", ""), target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        gp = np.zeros(10); gp[0] = kp
        bp = np.zeros(10); bp[1] = -kp; bp[2] = -kd
        a.gainprm = gp; a.biasprm = bp
        a.forcelimited = True; a.forcerange = [-eff, eff]
        a.ctrllimited = True; a.ctrlrange = list(j.range)


def _tri_mesh(spec, side=TRI_SIDE, h=2 * BRICK[2]):
    r = side / math.sqrt(3)
    pts = [(r * math.cos(a), r * math.sin(a)) for a in (math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 + 4 * math.pi / 3)]
    v = []
    for z in (-h / 2, h / 2):
        for x, y in pts:
            v += [x, y, z]
    spec.add_mesh(name="tri_prism", uservert=v)


def _add_scene(spec, blocks, seed, spread=1.0):
    rng = np.random.default_rng(seed)
    wb = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.83, 0.85], rgb2=[0.74, 0.75, 0.78], width=256, height=256)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.78, 0.86, 0.95], rgb2=[0.96, 0.97, 0.99], width=256, height=1536)
    m = spec.add_material(name="floor"); m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"; m.texrepeat = [6, 6]; m.reflectance = 0.05
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="floor", friction=[1.0, 0.005, 0.0001])
    wb.add_light(pos=[0.5, 0, 3.5], dir=[0, 0, -1], diffuse=[0.75, 0.75, 0.75], castshadow=True)
    wb.add_light(pos=[-1.5, 2, 3], dir=[0.4, -0.5, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    BOX = mujoco.mjtGeom.mjGEOM_BOX
    # table
    tb = wb.add_body(name="table", pos=[TABLE_C[0], TABLE_C[1], 0])
    tb.add_geom(name="table_top", type=BOX, size=[TABLE_HALF[0], TABLE_HALF[1], 0.02], pos=[0, 0, TABLE_Z - 0.02],
                rgba=[0.78, 0.66, 0.50, 1], friction=[0.9, 0.005, 0.0001])
    tb.add_geom(name="table_leg", type=BOX, size=[0.22, 0.30, (TABLE_Z - 0.04) / 2], pos=[0.05, 0, (TABLE_Z - 0.04) / 2],
                rgba=[0.55, 0.55, 0.58, 1])
    # bins on stands, one each side
    for name, sy, rgba in (("left", 1, (0.20, 0.45, 0.85, 1)), ("right", -1, (0.90, 0.50, 0.15, 1))):
        b = wb.add_body(name=f"bin_{name}", pos=[BIN_X, sy * BIN_Y, 0])
        b.add_geom(name=f"stand_{name}", type=BOX, size=[0.16, 0.16, BIN_Z / 2 - 0.005], pos=[0, 0, BIN_Z / 2 - 0.005], rgba=[0.55, 0.55, 0.58, 1])
        b.add_geom(name=f"bin_{name}_floor", type=BOX, size=[BIN_HALF + 0.01, BIN_HALF + 0.01, 0.005], pos=[0, 0, BIN_Z - 0.005], rgba=rgba)
        w, hh = 0.006, BIN_WALL_H / 2
        for i, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
            size = [w, BIN_HALF + 0.01, hh] if dx else [BIN_HALF + 0.01, w, hh]
            b.add_geom(name=f"bin_{name}_wall{i}", type=BOX, size=size,
                       pos=[dx * (BIN_HALF + 0.004), dy * (BIN_HALF + 0.004), BIN_Z + hh], rgba=rgba)
    # blocks
    _tri_mesh(spec)
    names = list(COLORS)
    col_of = {}
    for shp in ("square", "triangle"):                      # every shape gets every colour, so colour says nothing about shape
        idx = [i for i, s_ in enumerate(blocks) if s_ == shp]
        order = list(rng.permutation(len(names)))
        for k, i in enumerate(idx):
            col_of[i] = names[order[k % len(names)]]
    for i, shape in enumerate(blocks):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.0, 0.05) * spread
        pos = [PILE_C[0] + 0.8 * rad * math.cos(ang), PILE_C[1] + 1.5 * rad * math.sin(ang), TABLE_Z + 0.02 + 0.026 * i]
        b = wb.add_body(name=f"block{i}_{shape}", pos=pos, quat=rpy_quat(rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(0, 6.28)))
        b.add_freejoint(name=f"block{i}_free")
        rgba = COLORS[col_of[i]]
        kw = dict(rgba=list(rgba), density=450, friction=[1.0, 0.01, 0.0002], condim=4, solref=[0.004, 1.0])
        if shape == "square":
            b.add_geom(name=f"block{i}_geom", type=BOX, size=list(BRICK), **kw)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0047, 0.0012, 0], pos=[sx * 0.008, sy * 0.008, BRICK[2] + 0.0012],
                               rgba=list(rgba), contype=0, conaffinity=0, density=0)
        else:
            b.add_geom(name=f"block{i}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tri_prism", **kw)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0047, 0.0012, 0], pos=[0, 0, BRICK[2] + 0.0012],
                       rgba=list(rgba), contype=0, conaffinity=0, density=0)
    # cameras for the film
    wb.add_camera(name="overview", pos=[2.9, -2.2, 2.0], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="pelvis", fovy=42)
    wb.add_camera(name="top", pos=[0.3, 0, 5.2], xyaxes=[0, -1, 0, 1, 0, 0], fovy=50)
    wb.add_camera(name="table_close", pos=[0.95, -0.55, 1.35], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="table", fovy=40)


def _add_tip_sites(spec):
    """Fingertip pad sites, placed at the centre of each elastomer pad's bounding box."""
    m = spec.compile()
    todo = []
    for gid in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if n.endswith("_elastomer"):
            c = m.geom_aabb[gid, :3]
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[gid])
            p = m.geom_pos[gid] + R.reshape(3, 3) @ c
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid])
            # site z axis = outward pad normal (= minus the pad mesh's thin x axis)
            q = np.zeros(4); mujoco.mju_mulQuat(q, m.geom_quat[gid], np.array([0.70710678, 0, -0.70710678, 0]))
            todo.append((bname, n.replace("_elastomer", "_tip").split("h_", 1)[1], p, q))
    for bname, sname, p, q in todo:
        spec.body(bname).add_site(name=sname, pos=list(p), quat=list(q), size=[0.003, 0.003, 0.003], rgba=[1, 0, 0, 0.0])
    for side in ("left", "right"):
        spec.body(f"{side[0]}h_{side}_hand_C_MC").add_site(name=f"{side}_hand_c", pos=[0, 0, 0.07], size=[0.004, 0.004, 0.004], rgba=[0, 0, 1, 0.0])


def build(fixed_base=False, blocks=("square", "triangle") * 4, seed=1, timestep=0.002, spread=1.0, puppet=False):
    spec = _robot_spec(fixed_base, puppet)
    _add_body_actuators(spec)
    _add_scene(spec, blocks, seed, spread)
    _add_tip_sites(spec)
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    model = spec.compile()
    return model, spec


def home_qpos(model, data):
    mujoco.mj_resetData(model, data)
    for jn, v in HOME.items():
        j = model.joint(jn)
        data.qpos[j.qposadr[0]] = v
    for i in range(model.nu):
        jid = model.actuator_trnid[i, 0]
        data.ctrl[i] = data.qpos[model.jnt_qposadr[jid]]
    mujoco.mj_forward(model, data)


if __name__ == "__main__":
    import sys
    m, s = build(fixed_base="--fixed" in sys.argv)
    d = mujoco.MjData(m)
    home_qpos(m, d)
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom, "robot mass", round(float(m.body_subtreemass[m.body("pelvis").id]), 2))
    hinge = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == 3]
    print("hinge joints", len(hinge))
    print("sites", [m.site(i).name for i in range(m.nsite)])
    print("actuators", [m.actuator(i).name for i in range(m.nu)][:40])
