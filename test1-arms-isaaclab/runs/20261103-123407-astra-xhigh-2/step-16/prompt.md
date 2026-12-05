# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 16 of at most 20.

(Turns 1-9 are omitted; their effects are in the observation.)

# Your earlier turns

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

## Turn 13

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

Output:
```
0.05916967894730465, -0.1489809890848972, 1.1157135858459162], "correction_needed_xyz": [6.967894730464802e-05, 8.098908489720391e-05, -0.000713585845916187], "measured_target_minus_actual_xyz": [0.002869678947304645, 0.00048098908489721537, 0.005886414154083752], "predicted_position_error_m": 6.985807943410695e-05, "predicted_rotation_error_rad": 0.0, "actual_rotation_change_rad": 0.015093185073328139, "clearance_ok": true, "minimum_predicted_table_clearance_m": 0.07269220958095901, "actual_tip_table_clearances_m": {"thumb": 0.07600152656124992, "index": 0.08542564513058237, "middle": 0.08411165345190752, "ring": 0.07983124483530135, "pinky": 0.06680158368650657}, "maximum_arm_tracking_error_rad": 0.00635524072683058, "gap_m": 0.09573258022792842, "pinch_axis_world": [-0.7807926237627155, 0.6169862452491895, -0.0984421243728592], "hand_point_world": [-0.05096695020643978, -0.1477016967107619, 1.1044193964613687], "hand_base_world": [-0.16565135181140228, -0.18142179499107777, 1.1853808428677877], "hand_rotation": [[0.039027441972933584, 0.33024447230502474, 0.9430883028245896], [0.6933317151988035, 0.6706950421369363, -0.26355157429053666], [-0.7195610796000518, 0.6641587952277835, -0.2027934344155471]], "tips_world": {"thumb": [-0.0965433251951741, -0.11944814647347404, 1.1110015265612498], "index": [-0.021796032699435197, -0.1785138316963204, 1.1204256451305823], "middle": [-0.042308783799113826, -0.18537881545141133, 1.1191116534519074], "ring": [-0.04495275844910277, -0.2074365677386499, 1.1148312448353013], "pinky": [-0.05638791380875366, -0.21558538335926375, 1.1018015836865065]}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.5172, "right_shoulder_roll_joint": -0.6277, "right_shoulder_yaw_joint": 1.462, "right_elbow_joint": 0.776, "right_wrist_roll_joint": 1.0656, "right_wrist_pitch_joint": 0.2788, "right_wrist_yaw_joint": -0.6863}, "requested_arm_joints": {"right_shoulder_pitch_joint": -1.5235552407268307, "right_shoulder_roll_joint": -0.6294739516086714, "right_shoulder_yaw_joint": 1.460392060745195, "right_elbow_joint": 0.7762158626866184, "right_wrist_roll_joint": 1.0622903984912382, "right_wrist_pitch_joint": 0.27302060808069645, "right_wrist_yaw_joint": -0.6897930631989889}, "right_hand_joints": {"right_thumb_CMC_FE": 1.8557, "right_thumb_CMC_AA": -0.1765, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3112, "right_index_PIP": 0.1059, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3013, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "objects": {"orange_cube": {"position": [-0.0549, -0.1511, 1.0642], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 14

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")
table_z = 1.035

cube = np.asarray(
    obs["perceived_objects"]["orange_cube"]["position"], dtype=float
)
cube_xy = np.median(np.array([
    cube[:2],
    [-0.0635, -0.1468],
    [-0.0549, -0.1511],
    [-0.0591, -0.1539],
    [-0.0581, -0.1442],
    [-0.0597, -0.1504],
    [-0.0648, -0.1489],
]), axis=0)

def geometry(q):
    pose = kin.fk(q, base)
    tips = {
        f: np.asarray(kin.position(q, f"right_{f}_DP"))
        for f in fingers
    }
    return pose, tips, (tips["thumb"] + tips["index"]) / 2.0

pose0, tips0, center0 = geometry(q0)
R0 = pose0[:3, :3]
offset = R0.T @ (center0 - pose0[:3, 3])

desired = np.array([cube_xy[0], cube_xy[1], 1.075])
tracking_bias = np.array([0.00287, 0.00048, 0.00589])
target = desired + tracking_bias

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
    max(float(kin.limits[n][0]), q0[n] - 0.45) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.45) for n in joints
])
candidate = dict(q0)

for _ in range(120):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.00025:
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

    dq *= min(1.0, 0.07 / max(float(np.max(np.abs(dq))), 1e-9))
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
minimum_table_clearance = float("inf")
minimum_cube_clearance = float("inf")
violations = []

for fraction in np.linspace(0.0, 1.0, 51):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for link in links:
        predicted = np.asarray(kin.position(check, link))
        # Check both nominal geometry and the measured tracking-bias estimate.
        for label, p in (
            ("nominal", predicted),
            ("bias_estimate", predicted - float(fraction) * tracking_bias),
        ):
            if not np.all(np.isfinite(p)):
                clearance_ok = False
                continue

            if -0.25 <= p[0] <= 0.33 and abs(p[1]) <= 0.47:
                clearance = float(p[2] - table_z)
                minimum_table_clearance = min(
                    minimum_table_clearance, clearance
                )
                if clearance < 0.020:
                    clearance_ok = False
                    if len(violations) < 6:
                        violations.append([link, label, "table", clearance])

            if link in ("right_thumb_DP", "right_index_DP") and p[2] < 1.105:
                outside = np.maximum(
                    np.abs(p[:2] - cube_xy) - 0.025, 0.0
                )
                clearance = float(np.linalg.norm(outside))
                minimum_cube_clearance = min(
                    minimum_cube_clearance, clearance
                )
                if clearance < 0.010:
                    clearance_ok = False
                    if len(violations) < 6:
                        violations.append([link, label, "cube", clearance])

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(rotation_error)
    and position_error <= 0.004
    and rotation_error <= 0.05
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.0)

qa = obs["joint_pos"]
pose, tips, center = geometry(qa)
separation = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(separation))

print(json.dumps({
    "phase": "open_pinch_beside_cube" if executed else "descent_geometry_rejected",
    "sim_time": obs["sim_time"],
    "filtered_cube_xy": cube_xy.tolist(),
    "desired_midpoint": desired.tolist(),
    "compensated_target": target.tolist(),
    "midpoint_predicted": predicted_center.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (desired - center).tolist(),
    "measured_target_minus_actual_xyz": (target - center).tolist(),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": rotation_error,
    "minimum_checked_table_clearance_m": minimum_table_clearance,
    "minimum_checked_pinch_cube_clearance_m": (
        minimum_cube_clearance
        if np.isfinite(minimum_cube_clearance) else None
    ),
    "clearance_violations": violations,
    "gap_m": gap,
    "pinch_axis_world": (separation / max(gap, 1e-9)).tolist(),
    "hand_point_world": np.asarray(hand_point(obs, "right")).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {f: p.tolist() for f, p in tips.items()},
    "actual_tip_table_clearances_m": {
        f: float(p[2] - table_z) for f, p in tips.items()
    },
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints)
        if executed else None
    ),
    "right_arm_joints": {n: qa[n] for n in joints},
    "requested_arm_joints": targets,
    "right_hand_joints": {
        n: qa[n] for f in fingers for n in HAND_JOINTS["right"][f]
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
0.15037473339735868, 1.0753998749582783], "correction_needed_xyz": [0.00011119708965267455, -2.5266602641321745e-05, -0.0003998749582783123], "measured_target_minus_actual_xyz": [0.002981197089652672, 0.00045473339735868645, 0.0054901250417216385], "predicted_position_error_m": 4.191435778540547e-05, "predicted_rotation_error_rad": 0.0, "minimum_checked_table_clearance_m": 0.026109329947363147, "minimum_checked_pinch_cube_clearance_m": 0.01042047106136628, "clearance_violations": [], "gap_m": 0.09572614266483087, "pinch_axis_world": [-0.7815225489505973, 0.6176513702826845, -0.08791638225998329], "hand_point_world": [-0.051473994861149744, -0.1491104244330167, 1.0639878227911623], "hand_base_world": [-0.16504401050767545, -0.18266498602997705, 1.1465726624749675], "hand_rotation": [[0.029604853774937507, 0.3401864631214301, 0.9398919210061266], [0.6928273648095122, 0.6707982719580018, -0.26461303883227477], [-0.7204956287114359, 0.6590166955102192, -0.2158315843402833]], "tips_world": {"thumb": [-0.09691726659796625, -0.12081204180295443, 1.071191926882881], "index": [-0.022105127581339108, -0.17993742499176296, 1.0796078230336759], "middle": [-0.042647360616723216, -0.1867865575897937, 1.078582035886769], "ring": [-0.04536981979929649, -0.20884167406197493, 1.074356308560142], "pinky": [-0.05699750841562211, -0.21699040828288618, 1.0614911662963857]}, "actual_tip_table_clearances_m": {"thumb": 0.036191926882880976, "index": 0.04460782303367594, "middle": 0.04358203588676912, "ring": 0.03935630856014205, "pinky": 0.026491166296385815}, "maximum_arm_tracking_error_rad": 0.0063590866029819, "right_arm_joints": {"right_shoulder_pitch_joint": -1.4499, "right_shoulder_roll_joint": -0.466, "right_shoulder_yaw_joint": 1.4774, "right_elbow_joint": 1.0804, "right_wrist_roll_joint": 1.0287, "right_wrist_pitch_joint": 0.1409, "right_wrist_yaw_joint": -0.5891}, "requested_arm_joints": {"right_shoulder_pitch_joint": -1.4562590866029819, "right_shoulder_roll_joint": -0.4677582352193272, "right_shoulder_yaw_joint": 1.476388269325198, "right_elbow_joint": 1.0807379890441862, "right_wrist_roll_joint": 1.0264084672434657, "right_wrist_pitch_joint": 0.13502946309998168, "right_wrist_yaw_joint": -0.592563350347488}, "right_hand_joints": {"right_thumb_CMC_FE": 1.8557, "right_thumb_CMC_AA": -0.1764, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3111, "right_index_PIP": 0.1058, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3012, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "objects": {"orange_cube": {"position": [-0.0559, -0.1448, 1.061], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 15

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
fingers = ("thumb", "index", "middle", "ring", "pinky")
joints = [
    n for f in ("thumb", "index")
    for n in HAND_JOINTS["right"][f]
]
table_z = 1.035

cube_before = np.asarray(
    obs["perceived_objects"]["orange_cube"]["position"], dtype=float
)
cube_xy = np.median(np.array([
    cube_before[:2],
    [-0.0527, -0.1470],
    [-0.0559, -0.1448],
    [-0.0549, -0.1511],
    [-0.0635, -0.1468],
    [-0.0597, -0.1504],
    [-0.0591, -0.1539],
    [-0.0581, -0.1442],
    [-0.0648, -0.1489],
]), axis=0)

tips0 = {
    f: np.asarray(kin.position(q0, f"right_{f}_DP"))
    for f in fingers
}

# Bring contact points slightly lower and away from the cube's corners.
center_target = np.array([cube_xy[0], cube_xy[1], 1.070])
axis = np.array([-0.87, 0.49, -0.04])
axis /= np.linalg.norm(axis)
gap_target = 0.060
desired = {
    "thumb": center_target + 0.5 * gap_target * axis,
    "index": center_target - 0.5 * gap_target * axis,
}

def residual(q):
    return np.concatenate([
        desired[f] - kin.position(q, f"right_{f}_DP")
        for f in ("thumb", "index")
    ])

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.65) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.65) for n in joints
])
candidate = dict(q0)
candidate.update({
    n: float(v) for n, v in zip(
        joints, np.clip([q0[n] for n in joints], lower, upper)
    )
})

for _ in range(140):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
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
predicted_tips = {
    f: np.asarray(kin.position(candidate, f"right_{f}_DP"))
    for f in ("thumb", "index")
}
predicted_error = max(
    float(np.linalg.norm(predicted_tips[f] - desired[f]))
    for f in ("thumb", "index")
)

clearance_ok = True
minimum_clearance = float("inf")
maximum_tip_travel = 0.0
for fraction in np.linspace(0.0, 1.0, 41):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for f in fingers:
        p = np.asarray(kin.position(check, f"right_{f}_DP"))
        if not np.all(np.isfinite(p)):
            clearance_ok = False
            continue
        clearance = float(p[2] - table_z)
        minimum_clearance = min(minimum_clearance, clearance)
        clearance_ok = clearance_ok and clearance >= 0.020
        maximum_tip_travel = max(
            maximum_tip_travel, float(np.linalg.norm(p - tips0[f]))
        )

executed = bool(
    np.isfinite(predicted_error)
    and predicted_error <= 0.005
    and maximum_tip_travel <= 0.045
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=2.0)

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
    "phase": (
        "pinch_closed_grasp_unverified"
        if executed else "closure_geometry_rejected"
    ),
    "sim_time": obs["sim_time"],
    "filtered_cube_xy": cube_xy.tolist(),
    "cube_before": cube_before.tolist(),
    "desired_midpoint": center_target.tolist(),
    "actual_midpoint": center.tolist(),
    "midpoint_correction_xyz": (center_target - center).tolist(),
    "desired_gap_m": gap_target,
    "actual_gap_m": gap,
    "pinch_axis_world": (separation / max(gap, 1e-9)).tolist(),
    "predicted_tip_error_m": predicted_error,
    "desired_tips_world": {f: p.tolist() for f, p in desired.items()},
    "predicted_tips_world": {
        f: p.tolist() for f, p in predicted_tips.items()
    },
    "actual_tips_world": {f: p.tolist() for f, p in tips.items()},
    "actual_tip_errors_m": {
        f: float(np.linalg.norm(desired[f] - tips[f]))
        for f in ("thumb", "index")
    },
    "minimum_checked_table_clearance_m": minimum_clearance,
    "actual_tip_table_clearances_m": {
        f: float(p[2] - table_z) for f, p in tips.items()
    },
    "requested_finger_joints": targets,
    "finger_target_minus_actual_rad": {
        n: float(targets[n] - qa[n]) for n in joints
    },
    "right_arm_joints": {
        n: qa[n] for n in ARM_JOINTS["right"]
    },
    "right_hand_joints": {
        n: qa[n] for f in fingers for n in HAND_JOINTS["right"][f]
    },
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "hand_point_world": np.asarray(hand_point(obs, "right")).tolist(),
    "objects": obs["perceived_objects"]
}))
```

Output:
```
1902116368087, -0.13409020162420487, 1.0688003246177933], "index": [-0.034962587736465864, -0.16498790394422147, 1.0758399125498064]}, "actual_tips_world": {"thumb": [-0.09691726659796625, -0.12081204180295443, 1.071191926882881], "index": [-0.022105127581339108, -0.17993742499176296, 1.0796078230336759], "middle": [-0.042647360616723216, -0.1867865575897937, 1.078582035886769], "ring": [-0.04536981979929649, -0.20884167406197493, 1.074356308560142], "pinky": [-0.05699750841562211, -0.21699040828288618, 1.0614911662963857]}, "actual_tip_errors_m": {"thumb": 0.0178574240891608, "index": 0.02142026656963736}, "minimum_checked_table_clearance_m": 0.026491166296385815, "actual_tip_table_clearances_m": {"thumb": 0.036191926882880976, "index": 0.04460782303367594, "middle": 0.04358203588676912, "ring": 0.03935630856014205, "pinky": 0.026491166296385815}, "requested_finger_joints": {"right_thumb_CMC_FE": 1.889610512548515, "right_thumb_CMC_AA": -0.04886151718281544, "right_thumb_MCP_FE": -0.36718965789034597, "right_thumb_MCP_AA": 0.22880437007846022, "right_thumb_IP": 0.03, "right_index_MCP_FE": 1.0608040869653215, "right_index_MCP_AA": 0.268226943911684, "right_index_PIP": 0.0, "right_index_DIP": 0.03}, "finger_target_minus_actual_rad": {"right_thumb_CMC_FE": 0.03391051254851507, "right_thumb_CMC_AA": 0.12753848281718455, "right_thumb_MCP_FE": 0.155310342109654, "right_thumb_MCP_AA": -0.09219562992153979, "right_thumb_IP": 0.0, "right_index_MCP_FE": 0.3087040869653215, "right_index_MCP_AA": -0.042873056088315986, "right_index_PIP": -0.1058, "right_index_DIP": 0.0}, "right_arm_joints": {"right_shoulder_pitch_joint": -1.4499, "right_shoulder_roll_joint": -0.466, "right_shoulder_yaw_joint": 1.4774, "right_elbow_joint": 1.0804, "right_wrist_roll_joint": 1.0287, "right_wrist_pitch_joint": 0.1409, "right_wrist_yaw_joint": -0.5891}, "right_hand_joints": {"right_thumb_CMC_FE": 1.8557, "right_thumb_CMC_AA": -0.1764, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3111, "right_index_PIP": 0.1058, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3012, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "hand_base_world": [-0.16504401050767545, -0.18266498602997705, 1.1465726624749675], "hand_rotation": [[0.029604853774937507, 0.3401864631214301, 0.9398919210061266], [0.6928273648095122, 0.6707982719580018, -0.26461303883227477], [-0.7204956287114359, 0.6590166955102192, -0.2158315843402833]], "hand_point_world": [-0.051473994861149744, -0.1491104244330167, 1.0639878227911623], "objects": {"orange_cube": {"position": [-0.0673, -0.1488, 1.0522], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

# Latest observation

```json
{"sim_time": 156.1, "perceived_objects": {"orange_cube": {"position": [-0.064, -0.1417, 1.0638], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4916, 0.2309, 1.1066], "right_hand_C_MC": [-0.165, -0.1827, 1.1466], "left_thumb_DP": [-0.3698, 0.2501, 1.0981], "left_index_DP": [-0.3591, 0.2536, 1.0629], "left_middle_DP": [-0.3667, 0.242, 1.0452], "left_ring_DP": [-0.3734, 0.2275, 1.0273], "left_pinky_DP": [-0.3762, 0.2088, 1.0316], "right_thumb_DP": [-0.0969, -0.1208, 1.0712], "right_index_DP": [-0.0221, -0.18, 1.0796], "right_middle_DP": [-0.0426, -0.1868, 1.0786], "right_ring_DP": [-0.0454, -0.2089, 1.0744], "right_pinky_DP": [-0.057, -0.217, 1.0615], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6471, -0.0187, 1.4459], "left_elbow_link": [-0.7651, 0.1781, 1.1502], "right_elbow_link": [-0.4111, -0.2051, 1.2996], "left_wrist_yaw_link": [-0.5297, 0.2204, 1.1486], "right_wrist_yaw_link": [-0.2197, -0.1672, 1.1594]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9292, 0.0215, -0.3531, 0.1067], "right_hand_C_MC": [0.379, 0.6814, 0.1447, 0.6092]}, "joint_pos": {"waist_yaw_joint": -0.0, "waist_roll_joint": -0.0006, "waist_pitch_joint": 0.3712, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0331, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.4499, "right_shoulder_roll_joint": -0.466, "right_shoulder_yaw_joint": 1.4774, "right_elbow_joint": 1.0804, "right_wrist_roll_joint": 1.0287, "right_wrist_pitch_joint": 0.1409, "right_wrist_yaw_joint": -0.5891, "right_index_MCP_FE": 0.7521, "right_index_MCP_AA": 0.3111, "right_index_PIP": 0.1058, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4493, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_pinky_CMC": 0.1021, "right_pinky_MCP_FE": 0.1012, "right_pinky_MCP_AA": 0.3014, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.1014, "right_ring_MCP_AA": 0.3012, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.8557, "right_thumb_CMC_AA": -0.1764, "right_thumb_MCP_FE": -0.5225, "right_thumb_MCP_AA": 0.321, "right_thumb_IP": 0.03}}
```
