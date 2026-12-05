# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 13 of at most 20.

(Turns 1-6 are omitted; their effects are in the observation.)

# Your earlier turns

## Turn 7

```python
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

axis0 = thumb0 - index0
axis0 /= np.linalg.norm(axis0)
up0 = pose0[:3, 3] - center0
up0 -= np.dot(up0, axis0) * axis0
up0 /= np.linalg.norm(up0)
up_local = R0.T @ up0

vertical = np.array([0.0, 0.0, 1.0])
angle0 = float(np.arccos(np.clip(up0[2], -1.0, 1.0)))
step = min(0.60, angle0)
toward_vertical = vertical - np.dot(vertical, up0) * up0
if np.linalg.norm(toward_vertical) > 1e-8:
    toward_vertical /= np.linalg.norm(toward_vertical)
    up_target = np.cos(step) * up0 + np.sin(step) * toward_vertical
else:
    up_target = up0.copy()

target = center0.copy()
target[2] = max(1.250, float(center0[2]))

# Position plus palm-up direction leaves rotation about that direction free.
def residual(q):
    pose = kin.fk(q, base)
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.12 * (up_target - pose[:3, :3] @ up_local)
    ))

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.80) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.80) for n in joints
])
candidate = dict(q0)
candidate.update({
    n: float(v)
    for n, v in zip(
        joints, np.clip([q0[n] for n in joints], lower, upper)
    )
})

for iteration in range(140):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
        break

    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(candidate)
        delta = 1e-4
        if probe[name] + delta > kin.limits[name][1]:
            delta = -delta
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    values = np.array([candidate[n] for n in joints])
    free = np.ones(len(joints), dtype=bool)
    dq = np.zeros(len(joints))

    for active_iteration in range(len(joints) + 1):
        dq[:] = 0.0
        if not np.any(free):
            break
        J_free = J[:, free]
        dq[free] = -np.linalg.solve(
            J_free.T @ J_free + 0.003**2 * np.eye(int(free.sum())),
            J_free.T @ error
        )
        blocked = free & (
            ((values <= lower + 1e-5) & (dq < 0.0))
            | ((values >= upper - 1e-5) & (dq > 0.0))
        )
        if not np.any(blocked):
            break
        free[blocked] = False

    dq *= min(1.0, 0.10 / max(float(np.max(np.abs(dq))), 1e-9))
    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1, 0.03):
        proposed = np.clip(values + scale * dq, lower, upper)
        trial = dict(candidate)
        trial.update({n: float(v) for n, v in zip(joints, proposed)})
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error) - 1e-9:
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {n: float(candidate[n]) for n in joints}
position_error = float(np.linalg.norm(
    kin.position(candidate, base, tuple(offset)) - target
))
predicted_up = kin.fk(candidate, base)[:3, :3] @ up_local
direction_error = float(np.arccos(np.clip(
    np.dot(predicted_up, up_target), -1.0, 1.0
)))
largest_change = max(abs(targets[n] - q0[n]) for n in joints)

check_links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")
for fraction in np.linspace(0.0, 1.0, 41):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for link in check_links:
        point = np.asarray(kin.position(check, link))
        if not np.all(np.isfinite(point)):
            clearance_ok = False
            continue
        x, y, z = point
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.060:
                clearance_ok = False

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(direction_error)
    and position_error <= 0.007
    and direction_error <= 0.06
    and largest_change <= 0.801
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.0)

qa = obs["joint_pos"]
pose = kin.fk(qa, base)
tips = {
    finger: np.asarray(kin.position(qa, f"right_{finger}_DP"))
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))
axis = gap_vector / max(gap, 1e-9)
up = pose[:3, 3] - center
up -= np.dot(up, axis) * axis
up /= max(float(np.linalg.norm(up)), 1e-9)

print(json.dumps({
    "phase": "palm_reoriented_with_free_yaw" if executed else "no_motion_geometry_check",
    "sim_time": obs["sim_time"],
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": position_error,
    "predicted_palm_direction_error_rad": direction_error,
    "actual_palm_direction_error_rad": float(np.arccos(np.clip(
        np.dot(up, up_target), -1.0, 1.0
    ))),
    "remaining_palm_up_rotation_rad": float(np.arccos(np.clip(
        up[2], -1.0, 1.0
    ))),
    "largest_requested_joint_change_rad": largest_change,
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints) if executed else None
    ),
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "gap_m": gap,
    "pinch_axis_world": axis.tolist(),
    "palm_up_direction_world": up.tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {n: p.tolist() for n, p in tips.items()},
    "right_arm_joints": {n: qa[n] for n in joints},
    "requested_arm_joints": targets,
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "no_motion_geometry_check", "sim_time": 69.4, "midpoint_target": [-0.25617158725860456, -0.19332115197107647, 1.25], "midpoint_actual": [-0.25617158725860456, -0.19332115197107647, 1.2468585738035254], "correction_needed_xyz": [0.0, 0.0, 0.003141426196474617], "actual_position_error_m": 0.003141426196474617, "predicted_position_error_m": 0.0030546599723257676, "predicted_palm_direction_error_rad": 0.08357342564109517, "actual_palm_direction_error_rad": 0.6, "remaining_palm_up_rotation_rad": 1.5103845690083606, "largest_requested_joint_change_rad": 0.8, "maximum_arm_tracking_error_rad": null, "clearance_ok": true, "minimum_predicted_clearance_m": 0.18414782799442175, "gap_m": 0.07284248592378302, "pinch_axis_world": [-0.3789470660282495, 0.526802913783171, 0.7608402008162704], "palm_up_direction_world": [-0.7669344800983244, -0.6388789872973705, 0.060375018229390086], "hand_base_world": [-0.3690257865800696, -0.2386672118894397, 1.2979686910963053], "hand_rotation": [[0.4078642623681191, 0.5793575772920784, 0.7056851645225303], [0.892937625526045, -0.41440672775436216, -0.17586838237398628], [0.19054998385453822, 0.701863247211201, -0.6863518900272318]], "tips_world": {"thumb": [-0.2699733104201154, -0.17413433505514722, 1.274569319612629], "index": [-0.24236986409709377, -0.21250796888700574, 1.2191478279944217], "middle": [-0.25981092296896563, -0.21486968259499384, 1.2134115443029168], "ring": [-0.2726277584317521, -0.21895318015439946, 1.1952204663951047], "pinky": [-0.28592762842672437, -0.20755514422033647, 1.1873602300639452]}, "right_arm_joints": {"right_shoulder_pitch_joint": -0.7806, "right_shoulder_roll_joint": -1.4451, "right_shoulder_yaw_joint": 0.4424, "right_elbow_joint": -0.5668, "right_wrist_roll_joint": 2.2357, "right_wrist_pitch_joint": 0.1061, "right_wrist_yaw_joint": -1.2201}, "requested_arm_joints": {"right_shoulder_pitch_joint": -1.4743566563698831, "right_shoulder_roll_joint": -1.6083942510871974, "right_shoulder_yaw_joint": 1.2424, "right_elbow_joint": -0.7370681530433644, "right_wrist_roll_joint": 1.4357, "right_wrist_pitch_joint": 0.575999915599823, "right_wrist_yaw_joint": -1.21999990940094}, "objects": {"orange_cube": {"position": [-0.0625, -0.1592, 1.0653], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 8

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
fingers = ("thumb", "index", "middle", "ring", "pinky")
joints = list(ARM_JOINTS["right"])

def geometry(q):
    pose = kin.fk(q, base)
    tips = {
        f: np.asarray(kin.position(q, f"right_{f}_DP"))
        for f in fingers
    }
    center = (tips["thumb"] + tips["index"]) / 2.0
    separation = tips["thumb"] - tips["index"]
    gap = float(np.linalg.norm(separation))
    axis = separation / max(gap, 1e-9)
    up = pose[:3, 3] - center
    up -= np.dot(up, axis) * axis
    up /= max(float(np.linalg.norm(up)), 1e-9)
    tilt = float(np.arccos(np.clip(up[2], -1.0, 1.0)))
    return pose, tips, center, gap, axis, up, tilt

_, _, center0, _, _, _, tilt0 = geometry(q0)
target_center = center0.copy()
target_center[2] = max(1.250, float(center0[2]))

# This is the partial pose computed, but not executed, last turn.
requested = {
    "right_shoulder_pitch_joint": -1.4743566563698831,
    "right_shoulder_roll_joint": -1.6083942510871974,
    "right_shoulder_yaw_joint": 1.2424,
    "right_elbow_joint": -0.7370681530433644,
    "right_wrist_roll_joint": 1.4357,
    "right_wrist_pitch_joint": 0.575999915599823,
    "right_wrist_yaw_joint": -1.21999990940094,
}
targets = {
    n: float(np.clip(requested[n], *kin.limits[n]))
    for n in joints
}
candidate = dict(q0)
candidate.update(targets)
_, _, predicted_center, _, _, _, predicted_tilt = geometry(candidate)

position_error = float(np.linalg.norm(predicted_center - target_center))
largest_change = max(abs(targets[n] - q0[n]) for n in joints)
tilt_improvement = tilt0 - predicted_tilt

links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{f}_DP" for f in fingers],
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
            if clearance < 0.060:
                clearance_ok = False

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(predicted_tilt)
    and position_error <= 0.007
    and largest_change <= 0.81
    and tilt_improvement >= 0.35
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=4.0)

qa = obs["joint_pos"]
pose, tips, center, gap, axis, up, tilt = geometry(qa)
actual_error = float(np.linalg.norm(target_center - center))

print(json.dumps({
    "phase": (
        "partial_reorientation_executed"
        if executed else "no_motion_geometry_check"
    ),
    "sim_time": obs["sim_time"],
    "midpoint_start": center0.tolist(),
    "midpoint_target": target_center.tolist(),
    "midpoint_predicted": predicted_center.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target_center - center).tolist(),
    "actual_position_error_m": actual_error,
    "predicted_position_error_m": position_error,
    "palm_tilt_before_rad": tilt0,
    "palm_tilt_predicted_rad": predicted_tilt,
    "palm_tilt_actual_rad": tilt,
    "largest_requested_joint_change_rad": largest_change,
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints)
        if executed else None
    ),
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "gap_m": gap,
    "pinch_axis_world": axis.tolist(),
    "palm_up_direction_world": up.tolist(),
    "hand_point_world": np.asarray(hand_point(obs, "right")).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "midpoint_local": (
        pose[:3, :3].T @ (center - pose[:3, 3])
    ).tolist(),
    "tips_world": {f: p.tolist() for f, p in tips.items()},
    "right_arm_joints": {n: qa[n] for n in joints},
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "partial_reorientation_executed", "sim_time": 73.4, "midpoint_start": [-0.25617158725860456, -0.19332115197107647, 1.2468585738035254], "midpoint_target": [-0.25617158725860456, -0.19332115197107647, 1.25], "midpoint_predicted": [-0.25558528911424166, -0.1962815439297697, 1.2504724742013078], "midpoint_actual": [-0.2573796393593783, -0.19533636105691618, 1.2468267555179673], "correction_needed_xyz": [0.0012080521007737377, 0.0020152090858397143, 0.003173244482032711], "actual_position_error_m": 0.003948409563430043, "predicted_position_error_m": 0.003054651851534056, "palm_tilt_before_rad": 1.5103845690083606, "palm_tilt_predicted_rad": 0.9326494562023095, "palm_tilt_actual_rad": 0.9253013770765394, "largest_requested_joint_change_rad": 0.8, "maximum_arm_tracking_error_rad": 0.0050000000000001155, "clearance_ok": true, "minimum_predicted_clearance_m": 0.18414782799442175, "gap_m": 0.0733818924154938, "pinch_axis_world": [-0.7772105457044258, 0.616760663271019, -0.12469984718243007], "palm_up_direction_world": [-0.5535424497736132, -0.575912806744575, 0.6015938790631208], "hand_point_world": [-0.24900173033320247, -0.19413505296446357, 1.2361461218783707], "hand_base_world": [-0.36756878349657246, -0.22836402042228351, 1.3110763860895427], "hand_rotation": [[0.07458194498896312, 0.29638842387013686, 0.9521510033121944], [0.697709314168108, 0.66668161993337, -0.2621783160802171], [-0.7124881768835303, 0.6838784074309349, -0.15707053752110772]], "midpoint_local": [0.07703892840219156, 0.010738785173418053, 0.10634929203726835], "tips_world": {"thumb": [-0.285896229683913, -0.17270682873778492, 1.2422514001328824], "index": [-0.22886304903484359, -0.21796589337604744, 1.251402110903052], "middle": [-0.24107376747865195, -0.23190325252467658, 1.2510201400044636], "ring": [-0.24349080775940696, -0.25393418390827843, 1.2464790243434902], "pinky": [-0.254257778112317, -0.2620047219718918, 1.2328452599305058]}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.4707, "right_shoulder_roll_joint": -1.6067, "right_shoulder_yaw_joint": 1.2445, "right_elbow_joint": -0.7371, "right_wrist_roll_joint": 1.4407, "right_wrist_pitch_joint": 0.576, "right_wrist_yaw_joint": -1.2165}, "objects": {"orange_cube": {"position": [-0.0648, -0.1489, 1.0658], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 9

```python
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
```

Output:
```
68267555179673], "midpoint_target": [-0.13040600088665905, -0.16744917523619934, 1.215], "midpoint_predicted": [-0.13063416585290566, -0.16739748203628782, 1.2149863625141646], "midpoint_actual": [-0.13266089732283787, -0.1675759523333349, 1.2082436682552262], "correction_needed_xyz": [0.0022548964361788215, 0.0001267770971355442, 0.006756331744773858], "actual_position_error_m": 0.007123808603246513, "predicted_position_error_m": 0.00023434466018948296, "predicted_rotation_error_rad": 0.0, "maximum_arm_tracking_error_rad": 0.005346104433535004, "clearance_ok": true, "minimum_predicted_clearance_m": 0.16604403638944398, "gap_m": 0.07337511386990393, "pinch_axis_world": [-0.779710978719427, 0.6160199222939519, -0.11211710396432317], "hand_base_world": [-0.24164600370616768, -0.20049649410537124, 1.2745779124642984], "hand_rotation": [[0.061103191007007354, 0.3083703140775489, 0.9493019792002999], [0.6957355173302181, 0.6687978284059309, -0.262033763955385], [-0.7156945198857235, 0.6764742200742452, -0.1736784819639477]], "tips_world": {"thumb": [-0.16126658824741397, -0.14497568636111083, 1.2041303656201532], "index": [-0.10405520639826177, -0.19017621830555892, 1.2123569708902993], "middle": [-0.11626247822707854, -0.20412411863894694, 1.212236397888966], "ring": [-0.11874743507943962, -0.2261700034339943, 1.207802337798557], "pinky": [-0.12975870771441256, -0.23428852749170986, 1.1943873811139847]}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.5999, "right_shoulder_roll_joint": -1.1267, "right_shoulder_yaw_joint": 1.3865, "right_elbow_joint": -0.069, "right_wrist_roll_joint": 1.2642, "right_wrist_pitch_joint": 0.549, "right_wrist_yaw_joint": -0.9906}, "requested_arm_joints": {"right_shoulder_pitch_joint": -1.605246104433535, "right_shoulder_roll_joint": -1.1282542016644193, "right_shoulder_yaw_joint": 1.3839432378817051, "right_elbow_joint": -0.06866090567585015, "right_wrist_roll_joint": 1.259506063441895, "right_wrist_pitch_joint": 0.5438368618391095, "right_wrist_yaw_joint": -0.9940674694212275}, "pinch_finger_joints": {"right_thumb_CMC_FE": 1.875, "right_thumb_CMC_AA": -0.0706, "right_thumb_MCP_FE": -0.4934, "right_thumb_MCP_AA": 0.3183, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7529, "right_index_MCP_AA": 0.3113, "right_index_PIP": 0.4557, "right_index_DIP": 0.03}, "pinch_finger_limits": {"right_thumb_CMC_FE": [-0.1745000034570694, 1.919899821281433], "right_thumb_CMC_AA": [-0.3490999639034271, 0.3490999639034271], "right_thumb_MCP_FE": [-0.5235999226570129, 1.3962998390197754], "right_thumb_MCP_AA": [-0.3490999639034271, 0.3490999639034271], "right_thumb_IP": [0.0, 1.7452999353408813], "right_index_MCP_FE": [-0.1745329201221466, 1.5707999467849731], "right_index_MCP_AA": [-0.3490999639034271, 0.3490999639034271], "right_index_PIP": [0.0, 1.7452999353408813], "right_index_DIP": [0.0, 1.3962998390197754]}, "objects": {"orange_cube": {"position": [-0.0629, -0.1581, 1.0697], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 10

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

cube = np.asarray(obs["perceived_objects"]["orange_cube"]["position"], dtype=float)
cube_xy = np.median(np.array([
    cube[:2],
    [-0.0671, -0.1526],
    [-0.0629, -0.1581],
    [-0.0648, -0.1489],
    [-0.0662, -0.1422],
]), axis=0)

def geometry(q):
    pose = kin.fk(q, base)
    tips = {
        f: np.asarray(kin.position(q, f"right_{f}_DP"))
        for f in fingers
    }
    midpoint = (tips["thumb"] + tips["index"]) / 2.0
    return pose, tips, midpoint

pose0, tips0, center0 = geometry(q0)
R0 = pose0[:3, :3]
offset = R0.T @ (center0 - pose0[:3, 3])
target = np.array([cube_xy[0], cube_xy[1], 1.165])

def residual(q):
    pose = kin.fk(q, base)
    orientation = 0.5 * sum(
        (np.cross(pose[:3, k], R0[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.12 * orientation
    ))

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.70) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.70) for n in joints
])
candidate = dict(q0)
candidate.update({
    n: float(v)
    for n, v in zip(joints, np.clip([q0[n] for n in joints], lower, upper))
})

for _ in range(120):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0003:
        break
    J = np.zeros((6, len(joints)))
    for k, name in enumerate(joints):
        probe = dict(candidate)
        delta = 1e-4 if probe[name] + 1e-4 <= kin.limits[name][1] else -1e-4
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
            ((values <= lower + 1e-5) & (dq < 0))
            | ((values >= upper - 1e-5) & (dq > 0))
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
predicted_pose, _, predicted_center = geometry(candidate)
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
        point = np.asarray(kin.position(check, link))
        if not np.all(np.isfinite(point)):
            clearance_ok = False
            continue
        x, y, z = point
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            clearance_ok = clearance_ok and clearance >= 0.075

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(rotation_error)
    and position_error <= 0.008
    and rotation_error <= 0.10
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.0)

qa = obs["joint_pos"]
pose, tips, center = geometry(qa)
separation = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(separation))

# Geometry-only comparison with the supplied pinch reference.
reference_values = {
    "right_thumb_CMC_FE": 1.87,
    "right_thumb_CMC_AA": 0.27,
    "right_thumb_MCP_FE": -0.49,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.55,
    "right_index_DIP": 0.03,
}
q_reference = dict(qa)
q_reference.update({
    n: float(np.clip(v, *kin.limits[n]))
    for n, v in reference_values.items()
})
_, reference_tips, reference_center = geometry(q_reference)

print(json.dumps({
    "phase": "positioned_above_cube" if executed else "held_position_geometry_check",
    "sim_time": obs["sim_time"],
    "filtered_cube_xy": cube_xy.tolist(),
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": rotation_error,
    "minimum_predicted_table_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints) if executed else None
    ),
    "gap_m": gap,
    "pinch_axis_world": (separation / max(gap, 1e-9)).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "hand_point_world": np.asarray(hand_point(obs, "right")).tolist(),
    "tips_world": {f: p.tolist() for f, p in tips.items()},
    "reference_geometry_only": {
        "thumb_world": reference_tips["thumb"].tolist(),
        "index_world": reference_tips["index"].tolist(),
        "midpoint_world": reference_center.tolist(),
        "gap_m": float(np.linalg.norm(
            reference_tips["thumb"] - reference_tips["index"]
        ))
    },
    "right_arm_joints": {n: qa[n] for n in joints},
    "right_hand_joints": {
        n: qa[n] for f in fingers for n in HAND_JOINTS["right"][f]
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "positioned_above_cube", "sim_time": 79.9, "filtered_cube_xy": [-0.0648, -0.1518], "midpoint_target": [-0.0648, -0.1518, 1.165], "midpoint_actual": [-0.06761787035117015, -0.15221547080895906, 1.1584074897738565], "correction_needed_xyz": [0.0028178703511701486, 0.0004154708089590675, 0.006592510226143489], "actual_position_error_m": 0.007181517972609088, "predicted_position_error_m": 0.0002867913972168422, "predicted_rotation_error_rad": 0.0, "minimum_predicted_table_clearance_m": 0.11623427155072252, "maximum_arm_tracking_error_rad": 0.006219187212498145, "gap_m": 0.07337062150913153, "pinch_axis_world": [-0.7812528285499531, 0.6160994990557243, -0.10032659241688145], "hand_base_world": [-0.17549933417678554, -0.18496310554766865, 1.2266144297729542], "hand_rotation": [[0.04933532963452149, 0.3197791863096344, 0.9462068464388957], [0.6942192780264271, 0.6701222601328432, -0.26267068630258905], [-0.718070870515069, 0.6698339979337388, -0.1889361547641132]], "hand_point_world": [-0.059636832730324454, -0.15106851691451426, 1.1474225714541815], "tips_world": {"thumb": [-0.09627837314440867, -0.12961366923036752, 1.1547269775540965], "index": [-0.03895736755793163, -0.1748172723875506, 1.1620880019936164], "middle": [-0.05117387638580658, -0.18875734214070983, 1.162198306988761], "ring": [-0.053738035140238415, -0.2108117348187423, 1.1578525286551433], "pinky": [-0.06497079757115964, -0.21895266981852163, 1.1446431278639873]}, "reference_geometry_only": {"thumb_world": [-0.07680458413708963, -0.15120472757001835, 1.1599957135383716], "index_world": [-0.05218074901741064, -0.16398994804211822, 1.1604662105159085], "midpoint_world": [-0.06449266657725014, -0.15759733780606827, 1.16023096202714], "gap_m": 0.02774917090522182}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.5803, "right_shoulder_roll_joint": -0.7865, "right_shoulder_yaw_joint": 1.44, "right_elbow_joint": 0.503, "right_wrist_roll_joint": 1.118, "right_wrist_pitch_joint": 0.3987, "right_wrist_yaw_joint": -0.7678}, "right_hand_joints": {"right_thumb_CMC_FE": 1.8749, "right_thumb_CMC_AA": -0.0705, "right_thumb_MCP_FE": -0.4933, "right_thumb_MCP_AA": 0.3183, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7528, "right_index_MCP_AA": 0.3113, "right_index_PIP": 0.4557, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3013, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "objects": {"orange_cube": {"position": [-0.0597, -0.1504, 1.0606], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 11

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
fingers = ("thumb", "index", "middle", "ring", "pinky")
pinch_joints = [
    n for f in ("thumb", "index")
    for n in HAND_JOINTS["right"][f]
]

tips0 = {
    f: np.asarray(kin.position(q0, f"right_{f}_DP"))
    for f in fingers
}
center0 = (tips0["thumb"] + tips0["index"]) / 2.0
axis0 = tips0["thumb"] - tips0["index"]
axis0 /= np.linalg.norm(axis0)

desired_gap = 0.096
desired = {
    "thumb": center0 + 0.5 * desired_gap * axis0,
    "index": center0 - 0.5 * desired_gap * axis0,
}

def residual(q):
    return np.concatenate([
        desired[f] - kin.position(q, f"right_{f}_DP")
        for f in ("thumb", "index")
    ])

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.35)
    for n in pinch_joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.35)
    for n in pinch_joints
])
candidate = dict(q0)
candidate.update({
    n: float(v) for n, v in zip(
        pinch_joints,
        np.clip([q0[n] for n in pinch_joints], lower, upper)
    )
})

for _ in range(100):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0003:
        break

    J = np.zeros((6, len(pinch_joints)))
    for k, name in enumerate(pinch_joints):
        probe = dict(candidate)
        delta = (
            1e-4 if probe[name] + 1e-4 <= kin.limits[name][1]
            else -1e-4
        )
        probe[name] += delta
        J[:, k] = (residual(probe) - error) / delta

    values = np.array([candidate[n] for n in pinch_joints])
    free = np.ones(len(pinch_joints), dtype=bool)
    dq = np.zeros(len(pinch_joints))

    for _ in range(len(pinch_joints) + 1):
        dq[:] = 0.0
        if not free.any():
            break
        Jf = J[:, free]
        dq[free] = -Jf.T @ np.linalg.solve(
            Jf @ Jf.T + 0.002**2 * np.eye(6), error
        )
        blocked = free & (
            ((values <= lower + 1e-5) & (dq < 0.0))
            | ((values >= upper - 1e-5) & (dq > 0.0))
        )
        if not blocked.any():
            break
        free[blocked] = False

    dq *= min(1.0, 0.06 / max(float(np.max(np.abs(dq))), 1e-9))
    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1):
        trial = dict(candidate)
        trial.update({
            n: float(v) for n, v in zip(
                pinch_joints,
                np.clip(values + scale * dq, lower, upper)
            )
        })
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error) - 1e-9:
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {n: float(candidate[n]) for n in pinch_joints}
predicted_tips = {
    f: np.asarray(kin.position(candidate, f"right_{f}_DP"))
    for f in ("thumb", "index")
}
predicted_gap = float(np.linalg.norm(
    predicted_tips["thumb"] - predicted_tips["index"]
))
predicted_error = max(
    float(np.linalg.norm(predicted_tips[f] - desired[f]))
    for f in ("thumb", "index")
)

minimum_clearance = float("inf")
clearance_ok = True
for fraction in np.linspace(0.0, 1.0, 25):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in pinch_joints
    })
    for f in fingers:
        p = np.asarray(kin.position(check, f"right_{f}_DP"))
        if not np.all(np.isfinite(p)):
            clearance_ok = False
            continue
        clearance = float(p[2] - 1.035)
        minimum_clearance = min(minimum_clearance, clearance)
        clearance_ok = clearance_ok and clearance >= 0.080

executed = bool(
    np.isfinite(predicted_error)
    and predicted_error <= 0.004
    and 0.089 <= predicted_gap <= 0.102
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=1.2)

qa = obs["joint_pos"]
tips = {
    f: np.asarray(kin.position(qa, f"right_{f}_DP"))
    for f in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
separation = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(separation))
pose = kin.fk(qa, "right_hand_C_MC")

print(json.dumps({
    "phase": "opened_pinch_for_descent" if executed else "opening_geometry_rejected",
    "sim_time": obs["sim_time"],
    "desired_gap_m": desired_gap,
    "predicted_gap_m": predicted_gap,
    "actual_gap_m": gap,
    "predicted_tip_error_m": predicted_error,
    "actual_tip_errors_m": {
        f: float(np.linalg.norm(desired[f] - tips[f]))
        for f in ("thumb", "index")
    },
    "midpoint_before": center0.tolist(),
    "midpoint_actual": center.tolist(),
    "midpoint_correction_xyz": (center0 - center).tolist(),
    "pinch_axis_world": (separation / max(gap, 1e-9)).tolist(),
    "minimum_predicted_table_clearance_m": minimum_clearance,
    "maximum_finger_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in pinch_joints)
        if executed else None
    ),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {f: p.tolist() for f, p in tips.items()},
    "right_arm_joints": {n: qa[n] for n in ARM_JOINTS["right"]},
    "right_hand_joints": {
        n: qa[n] for f in fingers for n in HAND_JOINTS["right"][f]
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "opened_pinch_for_descent", "sim_time": 81.1, "desired_gap_m": 0.096, "predicted_gap_m": 0.09575238141779098, "actual_gap_m": 0.09573472851477301, "predicted_tip_error_m": 0.0008263372414509941, "actual_tip_errors_m": {"thumb": 0.0003967476041406181, "index": 0.0008012071232779526}, "midpoint_before": [-0.06761787035117015, -0.15221547080895906, 1.1584074897738565], "midpoint_actual": [-0.06798882950622641, -0.15235066537607275, 1.1585589415798005], "midpoint_correction_xyz": [0.00037095915505626353, 0.00013519456711369449, -0.00015145180594400287], "pinch_axis_world": [-0.7797617133376399, 0.6164071439727152, -0.10960795259536998], "minimum_predicted_table_clearance_m": 0.10964312786398733, "maximum_finger_tracking_error_rad": 0.00372768355149522, "hand_base_world": [-0.17547395163553947, -0.18494571885418107, 1.226586793066338], "hand_rotation": [[0.04931370224896569, 0.319686157885624, 0.9462394085212372], [0.6941037765263506, 0.6702614078474592, -0.2626208893086449], [-0.7181840028839468, 0.6697391745424924, -0.18884227950246033]], "tips_world": {"thumb": [-0.10531396747252302, -0.1228448800846755, 1.1533122977874115], "index": [-0.030663691539929806, -0.18185645066747, 1.1638055853721894], "middle": [-0.05114475860801392, -0.18874001423790654, 1.1621778833994756], "ring": [-0.053706792661165674, -0.21079535142760525, 1.1578356467869864], "pinky": [-0.0649381564167573, -0.2189394538415006, 1.1446270091652218]}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.5803, "right_shoulder_roll_joint": -0.7863, "right_shoulder_yaw_joint": 1.4401, "right_elbow_joint": 0.5033, "right_wrist_roll_joint": 1.1178, "right_wrist_pitch_joint": 0.3986, "right_wrist_yaw_joint": -0.7677}, "right_hand_joints": {"right_thumb_CMC_FE": 1.8558, "right_thumb_CMC_AA": -0.1766, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3112, "right_index_PIP": 0.1061, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3013, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "objects": {"orange_cube": {"position": [-0.0591, -0.1539, 1.0567], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 12

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

cube = np.asarray(
    obs["perceived_objects"]["orange_cube"]["position"], dtype=float
)
cube_xy = np.median(np.array([
    cube[:2],
    [-0.0576, -0.1552],
    [-0.0591, -0.1539],
    [-0.0597, -0.1504],
    [-0.0648, -0.1518],
]), axis=0)

def geometry(q):
    pose = kin.fk(q, base)
    tips = {
        f: np.asarray(kin.position(q, f"right_{f}_DP"))
        for f in fingers
    }
    midpoint = (tips["thumb"] + tips["index"]) / 2.0
    return pose, tips, midpoint

pose0, tips0, center0 = geometry(q0)
R0 = pose0[:3, :3]
offset = R0.T @ (center0 - pose0[:3, 3])

desired_center = np.array([cube_xy[0], cube_xy[1], 1.075])
# Compensate the repeatable error measured during the last arm motion.
tracking_correction = np.array([0.0028, 0.0004, 0.0066])
target = desired_center + tracking_correction

def residual(q):
    pose = kin.fk(q, base)
    orientation = 0.5 * sum(
        (np.cross(pose[:3, k], R0[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.12 * orientation
    ))

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.65) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.65) for n in joints
])
candidate = dict(q0)
candidate.update({
    n: float(v)
    for n, v in zip(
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
            n: float(v)
            for n, v in zip(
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
minimum_pinch_cube_xy_distance = float("inf")

for fraction in np.linspace(0.0, 1.0, 51):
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
            if clearance < 0.028:
                clearance_ok = False

        if link in ("right_thumb_DP", "right_index_DP"):
            # Distance outside the cube's horizontal footprint.
            outside = np.maximum(np.abs(p[:2] - cube_xy) - 0.025, 0.0)
            distance = float(np.linalg.norm(outside))
            minimum_pinch_cube_xy_distance = min(
                minimum_pinch_cube_xy_distance, distance
            )
            if p[2] < 1.105 and distance < 0.010:
                clearance_ok = False

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(rotation_error)
    and position_error <= 0.004
    and rotation_error <= 0.05
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.5)

qa = obs["joint_pos"]
pose, tips, center = geometry(qa)
separation = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(separation))

print(json.dumps({
    "phase": (
        "open_pinch_lowered_beside_cube"
        if executed else "descent_geometry_rejected"
    ),
    "sim_time": obs["sim_time"],
    "filtered_cube_xy": cube_xy.tolist(),
    "desired_midpoint": desired_center.tolist(),
    "compensated_ik_target": target.tolist(),
    "midpoint_predicted": predicted_center.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (desired_center - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(
        desired_center - center
    )),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": rotation_error,
    "actual_rotation_change_rad": float(np.arccos(np.clip(
        (np.trace(pose[:3, :3].T @ R0) - 1.0) / 2.0,
        -1.0, 1.0
    ))),
    "minimum_predicted_table_clearance_m": minimum_clearance,
    "minimum_predicted_pinch_cube_xy_distance_m":
        minimum_pinch_cube_xy_distance,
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
    "right_hand_joints": {
        n: qa[n] for f in fingers for n in HAND_JOINTS["right"][f]
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "descent_geometry_rejected", "sim_time": 81.1, "filtered_cube_xy": [-0.0591, -0.1518], "desired_midpoint": [-0.0591, -0.1518, 1.075], "compensated_ik_target": [-0.0563, -0.15139999999999998, 1.0816], "midpoint_predicted": [-0.05632234546162418, -0.15140008825911913, 1.0816095457571806], "midpoint_actual": [-0.06798882950622641, -0.15235066537607275, 1.1585589415798005], "correction_needed_xyz": [0.008888829506226409, 0.000550665376072762, -0.0835589415798006], "actual_position_error_m": 0.0840322035905503, "predicted_position_error_m": 2.4299154821159252e-05, "predicted_rotation_error_rad": 0.0, "actual_rotation_change_rad": 0.0, "minimum_predicted_table_clearance_m": 0.03268005099067306, "minimum_predicted_pinch_cube_xy_distance_m": 0.006113583988570686, "actual_tip_table_clearances_m": {"thumb": 0.11831229778741159, "index": 0.12880558537218945, "middle": 0.12717788339947567, "ring": 0.12283564678698644, "pinky": 0.10962700916522183}, "maximum_arm_tracking_error_rad": null, "gap_m": 0.09573472851477301, "pinch_axis_world": [-0.7797617133376399, 0.6164071439727152, -0.10960795259536998], "hand_point_world": [-0.05961017050353723, -0.15105438042385883, 1.1473954159775441], "hand_base_world": [-0.17547395163553947, -0.18494571885418107, 1.226586793066338], "hand_rotation": [[0.04931370224896569, 0.319686157885624, 0.9462394085212372], [0.6941037765263506, 0.6702614078474592, -0.2626208893086449], [-0.7181840028839468, 0.6697391745424924, -0.18884227950246033]], "tips_world": {"thumb": [-0.10531396747252302, -0.1228448800846755, 1.1533122977874115], "index": [-0.030663691539929806, -0.18185645066747, 1.1638055853721894], "middle": [-0.05114475860801392, -0.18874001423790654, 1.1621778833994756], "ring": [-0.053706792661165674, -0.21079535142760525, 1.1578356467869864], "pinky": [-0.0649381564167573, -0.2189394538415006, 1.1446270091652218]}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.5803, "right_shoulder_roll_joint": -0.7863, "right_shoulder_yaw_joint": 1.4401, "right_elbow_joint": 0.5033, "right_wrist_roll_joint": 1.1178, "right_wrist_pitch_joint": 0.3986, "right_wrist_yaw_joint": -0.7677}, "right_hand_joints": {"right_thumb_CMC_FE": 1.8558, "right_thumb_CMC_AA": -0.1766, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3112, "right_index_PIP": 0.1061, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3013, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "objects": {"orange_cube": {"position": [-0.0581, -0.1442, 1.0584], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

# Latest observation

```json
{"sim_time": 81.1, "perceived_objects": {"orange_cube": {"position": [-0.0548, -0.1414, 1.068], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4916, 0.2309, 1.1067], "right_hand_C_MC": [-0.1755, -0.1849, 1.2266], "left_thumb_DP": [-0.3698, 0.2501, 1.0982], "left_index_DP": [-0.3591, 0.2536, 1.063], "left_middle_DP": [-0.3667, 0.242, 1.0453], "left_ring_DP": [-0.3734, 0.2275, 1.0274], "left_pinky_DP": [-0.3762, 0.2088, 1.0317], "right_thumb_DP": [-0.1053, -0.1228, 1.1533], "right_index_DP": [-0.0307, -0.1819, 1.1638], "right_middle_DP": [-0.0511, -0.1887, 1.1622], "right_ring_DP": [-0.0537, -0.2108, 1.1579], "right_pinky_DP": [-0.0649, -0.2189, 1.1446], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6471, -0.0188, 1.4459], "left_elbow_link": [-0.7651, 0.1781, 1.1503], "right_elbow_link": [-0.4137, -0.2645, 1.3576], "left_wrist_yaw_link": [-0.5297, 0.2204, 1.1488], "right_wrist_yaw_link": [-0.2305, -0.1695, 1.2378]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9292, 0.0216, -0.3531, 0.1069], "right_hand_C_MC": [0.3768, 0.6726, 0.1513, 0.6186]}, "joint_pos": {"waist_yaw_joint": 0.0, "waist_roll_joint": -0.0002, "waist_pitch_joint": 0.3711, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0331, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.5803, "right_shoulder_roll_joint": -0.7863, "right_shoulder_yaw_joint": 1.4401, "right_elbow_joint": 0.5033, "right_wrist_roll_joint": 1.1178, "right_wrist_pitch_joint": 0.3986, "right_wrist_yaw_joint": -0.7677, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3112, "right_index_PIP": 0.1061, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3013, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.8558, "right_thumb_CMC_AA": -0.1766, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03}}
```
