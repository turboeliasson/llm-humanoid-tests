from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")
cube = np.asarray(obs["perceived_objects"]["orange_cube"]["position"])

pose0 = kin.fk(q0, base)
R0 = pose0[:3, :3]
center0 = (
    kin.position(q0, "right_thumb_DP")
    + kin.position(q0, "right_index_DP")
) / 2.0
offset = R0.T @ (center0 - pose0[:3, 3])

step_xy = cube[:2] - center0[:2]
step_xy *= min(1.0, 0.13 / max(float(np.linalg.norm(step_xy)), 1e-9))
target = center0.copy()
target[:2] += step_xy
target[2] = 1.215

def residual(q):
    pose = kin.fk(q, base)
    orientation = 0.5 * sum(
        (np.cross(pose[:3, k], R0[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.10 * orientation
    ))

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.85) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.85) for n in joints
])
candidate = dict(q0)
candidate.update(dict(zip(
    joints, np.clip([q0[n] for n in joints], lower, upper)
)))

for iteration in range(140):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
        break

    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(candidate)
        delta = 1e-4 if probe[name] + 1e-4 <= kin.limits[name][1] else -1e-4
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    values = np.array([candidate[n] for n in joints])
    free = np.ones(len(joints), dtype=bool)
    dq = np.zeros(len(joints))
    for _ in range(len(joints) + 1):
        dq[:] = 0.0
        if not free.any():
            break
        Jf = J[:, free]
        dq[free] = -np.linalg.solve(
            Jf.T @ Jf + 0.003**2 * np.eye(int(free.sum())),
            Jf.T @ error
        )
        blocked = free & (
            ((values <= lower + 1e-5) & (dq < 0.0))
            | ((values >= upper - 1e-5) & (dq > 0.0))
        )
        if not blocked.any():
            break
        free[blocked] = False

    dq *= min(1.0, 0.10 / max(float(np.max(np.abs(dq))), 1e-9))
    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1, 0.03):
        trial = dict(candidate)
        trial.update({
            n: float(v)
            for n, v in zip(joints, np.clip(values + scale * dq, lower, upper))
        })
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error) - 1e-9:
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {n: float(candidate[n]) for n in joints}
predicted_center = kin.position(candidate, base, tuple(offset))
position_error = float(np.linalg.norm(predicted_center - target))
predicted_R = kin.fk(candidate, base)[:3, :3]
rotation_error = float(np.arccos(np.clip(
    (np.trace(predicted_R.T @ R0) - 1.0) / 2.0, -1.0, 1.0
)))

links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{f}_DP" for f in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")
for fraction in np.linspace(0.0, 1.0, 41):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for link in links:
        point = np.asarray(kin.position(check, link))
        if not np.all(np.isfinite(point)):
            clearance_ok = False
            continue
        x, y, z = point
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            clearance_ok &= clearance >= 0.060

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(rotation_error)
    and position_error <= 0.008
    and rotation_error <= 0.10
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.5)

qa = obs["joint_pos"]
pose = kin.fk(qa, base)
tips = {
    f: np.asarray(kin.position(qa, f"right_{f}_DP"))
    for f in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
separation = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(separation))
axis = separation / max(gap, 1e-9)

print(json.dumps({
    "phase": "advanced_toward_cube_at_clearance" if executed else "no_motion_geometry_check",
    "sim_time": obs["sim_time"],
    "midpoint_start": center0.tolist(),
    "midpoint_target": target.tolist(),
    "midpoint_predicted": predicted_center.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": rotation_error,
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints) if executed else None
    ),
    "clearance_ok": bool(clearance_ok),
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "gap_m": gap,
    "pinch_axis_world": axis.tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {f: p.tolist() for f, p in tips.items()},
    "right_arm_joints": {n: qa[n] for n in joints},
    "requested_arm_joints": targets,
    "pinch_finger_joints": {
        n: qa[n]
        for f in ("thumb", "index") for n in HAND_JOINTS["right"][f]
    },
    "pinch_finger_limits": {
        n: [float(v) for v in kin.limits[n]]
        for f in ("thumb", "index") for n in HAND_JOINTS["right"][f]
    },
    "objects": obs["perceived_objects"]
}))
