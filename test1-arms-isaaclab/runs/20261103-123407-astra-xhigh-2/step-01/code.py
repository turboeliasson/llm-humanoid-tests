from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
link = "right_hand_C_MC"
p0 = np.asarray(hand_point(obs, "right"), dtype=float)
target = p0 + np.array([0.0, 0.0, 0.14])

targets, ik_error = kin.ik_position(
    q0, link, target, ARM_JOINTS["right"], offset=PALM_POINT["right"]
)
q1 = dict(q0)
q1.update(targets)

R0 = kin.fk(q0, link)[:3, :3]
R1 = kin.fk(q1, link)[:3, :3]
rotation_change = float(np.arccos(np.clip(
    (np.trace(R0.T @ R1) - 1.0) / 2.0, -1.0, 1.0
)))

check_links = [
    link, "right_wrist_yaw_link",
    *[f"right_{finger}_DP"
      for finger in ("thumb", "index", "middle", "ring", "pinky")]
]
clearance_ok = True
for fraction in np.linspace(0.0, 1.0, 21):
    qs = dict(q0)
    for name, value in targets.items():
        qs[name] = q0[name] + fraction * (value - q0[name])
    for body in check_links:
        x, y, z = kin.position(qs, body)
        if -0.24 <= x <= 0.32 and abs(y) <= 0.46 and z < 1.075:
            clearance_ok = False

if float(ik_error) <= 0.008 and rotation_change <= 0.60 and clearance_ok:
    obs = robot.move_joints(targets, duration=2.5)
    status = "raised"
else:
    status = "no_motion_geometry_check"

actual = np.asarray(hand_point(obs, "right"), dtype=float)
print(json.dumps({
    "phase": status,
    "sim_time": obs["sim_time"],
    "pinch_start": p0.tolist(),
    "pinch_target": target.tolist(),
    "pinch_actual": actual.tolist(),
    "position_error_m": float(np.linalg.norm(actual - target)),
    "ik_error_m": float(ik_error),
    "predicted_rotation_change_rad": rotation_change,
    "clearance_ok": clearance_ok,
    "right_bodies": {
        name: value for name, value in obs["bodies"].items()
        if name.startswith("right_")
    },
    "right_hand_rotation": kin.fk(obs["joint_pos"], link)[:3, :3].tolist(),
    "joint_pos": obs["joint_pos"],
    "objects": obs["perceived_objects"],
    "palm_offset": list(PALM_POINT["right"])
}))
