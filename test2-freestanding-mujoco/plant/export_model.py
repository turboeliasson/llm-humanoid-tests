"""Build the test scene from the files in vendor/ and export a self-contained model.

    python plant/export_model.py              # writes all four files into model/
    python plant/export_model.py --mjb-only   # writes only the two .mjb files, checks the committed json/npy

Writes model/scene.mjb (robot + scene, binary, meshes included), model/robot_only.mjb (robot alone, for
the harness kinematics), model/kinematics.json (the manufacturer-style kinematic description the AI gets) and
model/standing_qpos.npy (the start pose). The json and npy files are committed; the .mjb files are not (about
100 MB each). With --mjb-only the committed json and npy are left alone and compared with what this build gives.
The robot is the frozen copy of fable-robot's builder (plant/h2_build.py, commit dd63e22): Unitree H2 body
+ two Sharpa Wave hands, 75 actuated joints, floating base.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h2_build as hb  # noqa: E402

OUT = HERE.parent / "model"     # h2_build reads the robot files from test2-freestanding-mujoco/vendor/

TABLE_Z = 1.00
CUBE = 0.05          # 5 cm cube, 80 g (same object as the 3 Nov test)
CUBE_XY = (0.40, -0.17)
BIN_Y = 1.30
BIN_Z = 0.80
BOX = mujoco.mjtGeom.mjGEOM_BOX


def add_scene(spec):
    wb = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.83, 0.85], rgb2=[0.74, 0.75, 0.78], width=256, height=256)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.78, 0.86, 0.95], rgb2=[0.96, 0.97, 0.99], width=256, height=1536)
    m = spec.add_material(name="floor")
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    m.texrepeat = [6, 6]
    m.reflectance = 0.05
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="floor", friction=[1.0, 0.005, 0.0001])
    wb.add_light(pos=[0.5, 0, 3.5], dir=[0, 0, -1], diffuse=[0.75, 0.75, 0.75], castshadow=True)
    wb.add_light(pos=[-1.5, 2, 3], dir=[0.4, -0.5, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    tb = wb.add_body(name="table", pos=[0.60, 0, 0])
    tb.add_geom(name="table_top", type=BOX, size=[0.30, 0.45, 0.02], pos=[0, 0, TABLE_Z - 0.02], rgba=[0.78, 0.66, 0.50, 1], friction=[0.9, 0.005, 0.0001])
    tb.add_geom(name="table_leg", type=BOX, size=[0.20, 0.30, (TABLE_Z - 0.04) / 2], pos=[0.08, 0, (TABLE_Z - 0.04) / 2], rgba=[0.55, 0.55, 0.58, 1])
    b = wb.add_body(name="bin", pos=[0.0, BIN_Y, 0])
    b.add_geom(name="bin_stand", type=BOX, size=[0.18, 0.18, BIN_Z / 2 - 0.005], pos=[0, 0, BIN_Z / 2 - 0.005], rgba=[0.55, 0.55, 0.58, 1])
    b.add_geom(name="bin_floor", type=BOX, size=[0.20, 0.20, 0.005], pos=[0, 0, BIN_Z - 0.005], rgba=[0.20, 0.45, 0.85, 1])
    for i, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        size = [0.006, 0.20, 0.05] if dx else [0.20, 0.006, 0.05]
        b.add_geom(name=f"bin_wall{i}", type=BOX, size=size, pos=[dx * 0.194, dy * 0.194, BIN_Z + 0.05], rgba=[0.20, 0.45, 0.85, 1])
    c = wb.add_body(name="cube", pos=[CUBE_XY[0], CUBE_XY[1], TABLE_Z + CUBE / 2 + 0.001])
    c.add_freejoint(name="cube_free")
    c.add_geom(name="cube_geom", type=BOX, size=[CUBE / 2] * 3, mass=0.080, rgba=[0.95, 0.45, 0.05, 1],
               friction=[1.0, 0.01, 0.0002], condim=4, solref=[0.004, 1.0])
    wb.add_camera(name="overview", pos=[2.6, -2.4, 1.9], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="pelvis", fovy=42)
    wb.add_camera(name="side", pos=[0.2, -3.2, 1.3], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="pelvis", fovy=40)
    wb.add_camera(name="table_close", pos=[1.05, -0.75, 1.40], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="table", fovy=40)


def add_sensors_sites(spec):
    """IMU site on the pelvis and four sole-corner sites per foot (from the foot collision geoms' bounding box)."""
    m = spec.compile()  # the H2 model already carries an "imu" site
    feet = {}
    for side in ("left", "right"):
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for g in range(m.ngeom):   # the sole is a row of capsules named <side>_footN_collision
            n = m.geom(g).name
            if not (n.startswith(f"{side}_foot") and n.endswith("_collision")):
                continue
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            ax = R.reshape(3, 3)[:, 2]
            rad, half = m.geom_size[g, 0], m.geom_size[g, 1]
            for s in (-1, 1):
                p = m.geom_pos[g] + s * half * ax
                lo, hi = np.minimum(lo, p - rad), np.maximum(hi, p + rad)
            foot_body = m.body(m.geom_bodyid[g]).name
        feet[side] = (lo, hi, foot_body)
    for side, (lo, hi, foot_body) in feet.items():
        b = spec.body(foot_body)
        for nx, x in (("heel", lo[0]), ("toe", hi[0])):
            for ny, y in (("in", lo[1] if side == "left" else hi[1]), ("out", hi[1] if side == "left" else lo[1])):
                b.add_site(name=f"{side}_sole_{nx}_{ny}", pos=[float(x), float(y), float(lo[2])], size=[0.004] * 3, rgba=[0, 1, 0, 0])
        b.add_site(name=f"{side}_sole", pos=[float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(lo[2])], size=[0.004] * 3, rgba=[0, 1, 0, 0])
    return feet


def build(scene=True):
    spec = hb._robot_spec(False, False)
    hb._add_body_actuators(spec)
    if scene:
        add_scene(spec)
    else:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1])
    hb._add_tip_sites(spec)
    add_sensors_sites(spec)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    return spec.compile()


def kinematics_json(m):
    """URDF-like description: every robot link with its parent, fixed offset, joint, inertia, plus named points."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    root = m.body("pelvis").id
    robot_bodies = [b for b in range(m.nbody) if b == root or m.body_rootid[b] == m.body_rootid[root] and b != 0]
    links = []
    for b in robot_bodies:
        L = {"name": m.body(b).name, "parent": m.body(m.body_parentid[b]).name if b != root else None,
             "pos_in_parent": [round(float(x), 6) for x in m.body_pos[b]],
             "quat_wxyz_in_parent": [round(float(x), 6) for x in m.body_quat[b]],
             "mass_kg": round(float(m.body_mass[b]), 5), "com_in_link": [round(float(x), 6) for x in m.body_ipos[b]]}
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                L["joint"] = {"name": m.joint(j).name, "axis_in_link": [round(float(x), 6) for x in m.jnt_axis[j]],
                              "anchor_in_link": [round(float(x), 6) for x in m.jnt_pos[j]],
                              "range_rad": [round(float(x), 4) for x in m.jnt_range[j]]}
        links.append(L)
    acts = {}
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        acts[m.joint(j).name] = {"default_kp": round(float(m.actuator_gainprm[a, 0]), 3),
                                 "default_kd": round(float(-m.actuator_biasprm[a, 2]), 3),
                                 "max_torque_Nm": round(float(m.actuator_forcerange[a, 1]), 2)}
    points = {}
    for s in range(m.nsite):
        b = m.site_bodyid[s]
        if b in robot_bodies:
            points[m.site(s).name] = {"link": m.body(b).name, "pos_in_link": [round(float(x), 6) for x in m.site_pos[s]],
                                      "quat_wxyz_in_link": [round(float(x), 6) for x in m.site_quat[s]]}
    cam = m.camera("head_cam")
    camera = {"name": "head_cam", "link": m.body(m.cam_bodyid[cam.id]).name, "pos_in_link": [round(float(x), 6) for x in m.cam_pos[cam.id]],
              "quat_wxyz_in_link": [round(float(x), 6) for x in m.cam_quat[cam.id]], "fovy_deg": float(m.cam_fovy[cam.id]),
              "convention": "camera looks along its -z axis, +x right, +y up", "image_size": [640, 480]}
    return {"root_link": "pelvis", "total_mass_kg": round(float(m.body_subtreemass[root]), 3),
            "frame_note": "Each link frame is given relative to its parent link. A hinge joint rotates the link about axis_in_link through anchor_in_link.",
            "links": links, "motors": acts, "points": points, "camera": camera}


def standing_qpos(m):
    """Home pose with the pelvis height set so the soles rest on the floor."""
    d = mujoco.MjData(m)
    hb.home_qpos(m, d)
    low = min(d.site_xpos[m.site(f"{s}_sole").id][2] for s in ("left", "right"))
    d.qpos[2] -= low - 0.0005
    mujoco.mj_forward(m, d)
    return d.qpos.copy()


def check_committed(m, q):
    """Compare this build's kinematics.json and standing pose with the committed copies. Returns True if they match."""
    ok = True
    kin_path, q_path = OUT / "kinematics.json", OUT / "standing_qpos.npy"
    if kin_path.exists():
        same = json.loads(kin_path.read_text()) == json.loads(json.dumps(kinematics_json(m), indent=0))
        print("kinematics.json", "matches the committed file" if same else "DIFFERS from the committed file")
        ok &= same
    if q_path.exists():
        q0 = np.load(q_path)
        diff = float(np.abs(q0 - q).max()) if q0.shape == q.shape else float("inf")
        print("standing_qpos.npy", "matches the committed file" if diff == 0.0 else f"DIFFERS from the committed file (max abs diff {diff:.3g})")
        ok &= diff == 0.0
    return ok


if __name__ == "__main__":
    mjb_only = "--mjb-only" in sys.argv
    OUT.mkdir(exist_ok=True)
    m = build(True)
    mujoco.mj_saveModel(m, str(OUT / "scene.mjb"))
    r = build(False)
    mujoco.mj_saveModel(r, str(OUT / "robot_only.mjb"))
    q = standing_qpos(m)
    if mjb_only:
        if not check_committed(m, q):
            print("warning: this MuJoCo build differs from the one the committed files came from; the plant keeps using "
                  "the committed standing pose")
    else:
        (OUT / "kinematics.json").write_text(json.dumps(kinematics_json(m), indent=0))
        np.save(OUT / "standing_qpos.npy", q)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    com = d.subtree_com[m.body("pelvis").id]
    soles = {s: d.site_xpos[m.site(f"{s}_sole").id].round(3).tolist() for s in ("left", "right")}
    corners = {m.site(i).name: d.site_xpos[i].round(3).tolist() for i in range(m.nsite) if "_sole_" in m.site(i).name}
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "mass", round(float(m.body_subtreemass[m.body('pelvis').id]), 2))
    print("pelvis z", round(float(q[2]), 4), "com", com.round(3).tolist(), "soles", soles)
    print("corners", corners)
    print("mujoco", mujoco.__version__)
