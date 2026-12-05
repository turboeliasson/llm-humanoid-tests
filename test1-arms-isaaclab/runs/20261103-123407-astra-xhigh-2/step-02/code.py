from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
side = "right"
base = "right_hand_C_MC"
thumb_link = "right_thumb_DP"
index_link = "right_index_DP"

thumb0 = kin.position(q0, thumb_link)
index0 = kin.position(q0, index_link)
center0 = (thumb0 + index0) / 2.0
gap0 = float(np.linalg.norm(thumb0 - index0))
axis = (thumb0 - index0) / max(gap0, 1e-9)
desired_gap = 0.075

targets = {}
errors = {}
for finger, link, sign in (
    ("thumb", thumb_link, 1.0),
    ("index", index_link, -1.0),
):
    fingertip_target = center0 + sign * desired_gap * axis / 2.0
    solution, error = kin.ik_position(
        q0, link, fingertip_target, HAND_JOINTS[side][finger]
    )
    targets.update({
        name: float(np.clip(value, *kin.limits[name]))
        for name, value in solution.items()
    })
    errors[finger] = float(error)

q_candidate = dict(q0)
q_candidate.update(targets)
predicted_gap = float(np.linalg.norm(
    kin.position(q_candidate, thumb_link)
    - kin.position(q_candidate, index_link)
))
largest_change = max(
    (abs(value - q0[name]) for name, value in targets.items()),
    default=0.0
)

clearance_ok = True
for fraction in np.linspace(0.0, 1.0, 15):
    q_check = dict(q0)
    q_check.update({
        name: q0[name] + fraction * (value - q0[name])
        for name, value in targets.items()
    })
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        x, y, z = kin.position(q_check, f"right_{finger}_DP")
        if -0.24 <= x <= 0.32 and abs(y) <= 0.46 and z < 1.075:
            clearance_ok = False

if (
    max(errors.values()) <= 0.006
    and 0.067 <= predicted_gap <= 0.085
    and largest_change <= 0.8
    and clearance_ok
):
    obs = robot.move_joints(targets, duration=1.5)
    phase = "pinch_opened"
else:
    phase = "opening_geometry_check_failed"

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
rotation = pose[:3, :3]
origin = pose[:3, 3]
tips = {
    finger: kin.position(q_actual, f"right_{finger}_DP")
    for finger in ("thumb", "index", "middle", "ring", "pinky")
}
actual_gap = float(np.linalg.norm(tips["thumb"] - tips["index"]))
actual_center = (tips["thumb"] + tips["index"]) / 2.0

print(json.dumps({
    "phase": phase,
    "sim_time": obs["sim_time"],
    "gap_before_m": gap0,
    "gap_predicted_m": predicted_gap,
    "gap_actual_m": actual_gap,
    "finger_ik_errors_m": errors,
    "largest_requested_joint_change_rad": largest_change,
    "clearance_ok": clearance_ok,
    "maximum_joint_tracking_error_rad": (
        max(abs(q_actual[name] - value) for name, value in targets.items())
        if phase == "pinch_opened" else None
    ),
    "fingertip_midpoint_world": actual_center.tolist(),
    "hand_point_world": np.asarray(hand_point(obs, side)).tolist(),
    "hand_base_world": origin.tolist(),
    "hand_rotation": rotation.tolist(),
    "tips_world": {name: value.tolist() for name, value in tips.items()},
    "tips_local": {
        name: (rotation.T @ (value - origin)).tolist()
        for name, value in tips.items()
    },
    "pinch_joints_actual": {
        name: q_actual[name]
        for finger in ("thumb", "index")
        for name in HAND_JOINTS[side][finger]
    },
    "objects": obs["perceived_objects"]
}))
