I’ll align the open pinch just above the cube, then check the remaining descent from the measured hand position.

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

cube = np.asarray(obs["perceived_objects"]["orange_cube"]["position"])
cube_xy = np.median(np.array([
    cube[:2],
    [-0.0548, -0.1414],
    [-0.0581, -0.1442],
    [-0.0591, -0.1539],
    [-0.0597, -0.1504],
    [-0.0629, -0.1581],
    [-0.0648, -0.1489],
]), axis=0)

def geometry(q):
    pose = kin.fk(q, base)
    tips = {
        f: np.asarray(kin.position(q, f"right_{f}_DP"))
        for f in fingers
    }
    center = (tips["thumb"] + tips["index"]) / 2.0
    return pose, tips, center

pose0, tips0, center0 = geometry(q0)
R0 = pose0[:3, :3]
offset = R0.T @ (center0 - pose0[:3, 3])
desired_center = np.array([cube_xy[0], cube_xy[1], 1.115])
target = desired_center + np.array([0.0028, 0.0004, 0.0066])

def residual(q):
    pose = kin.fk(q, base)
    rotation = 0.5 * sum(
        (np.cross(pose[:3, k], R0[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.12 * rotation
    ))

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.55) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.55) for n in joints
])
candidate = dict(q0)
candidate.update({
    n: float(v) for n, v in zip(
        joints, np.clip([q0[n] for n in joints], lower, upper)
    )
})

for _ in range(120):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0003:
        break

    J = np.zeros((6, len(joints)))
    for k, name in enumerate(joints):
        probe = dict(candidate)
        delta = (
            1e-4 if probe[name] + 1e-4 <= kin.limits[name][1]
            else -1e-4
        )
        probe[name] += delta
        J[:, k] = (residual(probe) - error) / delta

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

    dq *= min(1.0, 0.08 / max(float(np.max(np.abs(dq))), 1e-9))
    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1, 0.03):
        trial = dict(candidate)
        trial.update({
            n: float(v) for n, v in zip(
                joints, np.clip(values + scale * dq, lower, upper)
            )
        })
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error) - 1e-9:
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {n: float(candidate[n]) for n in joints}
predicted_pose, predicted_tips, predicted_center = geometry(candidate)
position_error = float(np.linalg.norm(predicted_center - target))
rotation_error = float(np.arccos(np.clip(
    (np.trace(predicted_pose[:3, :3].T @ R0) - 1.0) / 2.0,
    -1.0, 1.0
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
        p = np.asarray(kin.position(check, link))
        if not np.all(np.isfinite(p)):
            clearance_ok = False
            continue
        if -0.25 <= p[0] <= 0.33 and abs(p[1]) <= 0.47:
            clearance = float(p[2] - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.060:
                clearance_ok = False
        if link in ("right_thumb_DP", "right_index_DP"):
            if p[2] < 1.105:
                clearance_ok = False

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(rotation_error)
    and position_error <= 0.004
    and rotation_error <= 0.05
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=2.5)

qa = obs["joint_pos"]
pose, tips, center = geometry(qa)
separation = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(separation))

print(json.dumps({
    "phase": (
        "aligned_above_cube_for_final_descent"
        if executed else "alignment_geometry_rejected"
    ),
    "sim_time": obs["sim_time"],
    "filtered_cube_xy": cube_xy.tolist(),
    "desired_midpoint": desired_center.tolist(),
    "compensated_target": target.tolist(),
    "midpoint_predicted": predicted_center.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (desired_center - center).tolist(),
    "measured_target_minus_actual_xyz": (target - center).tolist(),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": rotation_error,
    "actual_rotation_change_rad": float(np.arccos(np.clip(
        (np.trace(pose[:3, :3].T @ R0) - 1.0) / 2.0,
        -1.0, 1.0
    ))),
    "clearance_ok": bool(clearance_ok),
    "minimum_predicted_table_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "actual_tip_table_clearances_m": {
        f: float(p[2] - 1.035) for f, p in tips.items()
    },
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints)
        if executed else None
    ),
    "gap_m": gap,
    "pinch_axis_world": (separation / max(gap, 1e-9)).tolist(),
    "hand_point_world": np.asarray(hand_point(obs, "right")).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {f: p.tolist() for f, p in tips.items()},
    "right_arm_joints": {n: qa[n] for n in joints},
    "requested_arm_joints": targets,
    "right_hand_joints": {
        n: qa[n] for f in fingers for n in HAND_JOINTS["right"][f]
    },
    "objects": obs["perceived_objects"]
}))
```