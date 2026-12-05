from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

pose0 = kin.fk(q0, base)
R0 = pose0[:3, :3]
thumb0 = kin.position(q0, "right_thumb_DP")
index0 = kin.position(q0, "right_index_DP")
center0 = (thumb0 + index0) / 2.0
offset = R0.T @ (center0 - pose0[:3, 3])

# Choose a horizontal pinch with the palm and unused fingers above it.
axis_local = R0.T @ (thumb0 - index0)
axis_local /= np.linalg.norm(axis_local)
up_local = -offset + np.dot(offset, axis_local) * axis_local
up_local /= np.linalg.norm(up_local)
axis_world = np.array([-1.0, 0.0, 0.0])
up_world = np.array([0.0, 0.0, 1.0])

local_basis = np.column_stack((
    axis_local, np.cross(up_local, axis_local), up_local
))
world_basis = np.column_stack((
    axis_world, np.cross(up_world, axis_world), up_world
))
R_goal = world_basis @ local_basis.T

def rotation_error(A, B):
    return float(np.arccos(np.clip(
        (np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0
    )))

# Take only a small part of the required rotation this turn.
relative = R_goal @ R0.T
angle = rotation_error(np.eye(3), relative)
if angle < 1e-8:
    R_target = R0.copy()
else:
    eigenvalues, eigenvectors = np.linalg.eig(relative)
    axis = np.real(eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))])
    axis /= np.linalg.norm(axis)
    skew_vector = np.array([
        relative[2, 1] - relative[1, 2],
        relative[0, 2] - relative[2, 0],
        relative[1, 0] - relative[0, 1]
    ])
    if np.dot(axis, skew_vector) < 0.0:
        axis = -axis
    step_angle = min(angle, 0.50)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0]
    ])
    incremental = (
        np.eye(3) + np.sin(step_angle) * K
        + (1.0 - np.cos(step_angle)) * (K @ K)
    )
    R_target = incremental @ R0

target = center0.copy()
target[2] = max(float(center0[2]), 1.245)

# Numerical pose IK uses only manufacturer geometry.
def residual(q):
    pose = kin.fk(q, base)
    R = pose[:3, :3]
    p = kin.position(q, base, tuple(offset))
    orientation = 0.5 * sum(
        (np.cross(R[:, k], R_target[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((target - p, 0.12 * orientation))

q_candidate = dict(q0)
for iteration in range(100):
    error = residual(q_candidate)
    if np.linalg.norm(error) < 0.0005:
        break
    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(q_candidate)
        lo, hi = kin.limits[name]
        delta = 1e-4 if probe[name] + 1e-4 <= hi else -1e-4
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    dq = -J.T @ np.linalg.solve(
        J @ J.T + (0.003 ** 2) * np.eye(6), error
    )
    dq *= min(1.0, 0.12 / max(float(np.max(np.abs(dq))), 1e-9))

    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1):
        trial = dict(q_candidate)
        for name, change in zip(joints, dq):
            trial[name] = float(np.clip(
                trial[name] + scale * change, *kin.limits[name]
            ))
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error):
            q_candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {name: q_candidate[name] for name in joints}
predicted_position_error = float(np.linalg.norm(
    kin.position(q_candidate, base, tuple(offset)) - target
))
predicted_rotation_error = rotation_error(
    kin.fk(q_candidate, base)[:3, :3], R_target
)
largest_change = max(abs(targets[name] - q0[name]) for name in joints)

links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")
for fraction in np.linspace(0.0, 1.0, 31):
    q_check = dict(q0)
    q_check.update({
        name: q0[name] + float(fraction) * (value - q0[name])
        for name, value in targets.items()
    })
    for link in links:
        x, y, z = kin.position(q_check, link)
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.055:
                clearance_ok = False

if (
    predicted_position_error <= 0.008
    and predicted_rotation_error <= 0.06
    and largest_change <= 0.75
    and clearance_ok
):
    obs = robot.move_joints(targets, duration=2.5)
    phase = "partial_pinch_reorientation"
else:
    phase = "no_motion_geometry_check"

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
tips = {
    finger: kin.position(q_actual, f"right_{finger}_DP")
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))

print(json.dumps({
    "phase": phase,
    "sim_time": obs["sim_time"],
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": predicted_position_error,
    "predicted_rotation_error_rad": predicted_rotation_error,
    "actual_rotation_error_rad": rotation_error(
        pose[:3, :3], R_target
    ),
    "remaining_rotation_to_horizontal_grip_rad": rotation_error(
        pose[:3, :3], R_goal
    ),
    "largest_requested_joint_change_rad": largest_change,
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "maximum_arm_tracking_error_rad": (
        max(abs(q_actual[name] - targets[name]) for name in joints)
        if phase == "partial_pinch_reorientation" else None
    ),
    "gap_m": gap,
    "pinch_axis_world": (gap_vector / max(gap, 1e-9)).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "goal_hand_rotation": R_goal.tolist(),
    "tips_world": {name: point.tolist() for name, point in tips.items()},
    "right_arm_joints": {name: q_actual[name] for name in joints},
    "objects": obs["perceived_objects"]
}))
