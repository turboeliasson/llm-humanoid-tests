I’ll close the pinch slightly higher than the previous target, then check the actual fingertip positions before lifting.

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
fingers = ("thumb", "index", "middle", "ring", "pinky")
joints = [
    n for f in ("thumb", "index")
    for n in HAND_JOINTS["right"][f]
]
cube_before = np.asarray(
    obs["perceived_objects"]["orange_cube"]["position"], dtype=float
)
cube_xy = np.median(np.array([
    cube_before[:2],
    [-0.0640, -0.1417],
    [-0.0673, -0.1488],
    [-0.0559, -0.1448],
    [-0.0549, -0.1511],
    [-0.0635, -0.1468],
    [-0.0597, -0.1504],
    [-0.0591, -0.1539],
    [-0.0581, -0.1442],
]), axis=0)

center_target = np.array([cube_xy[0], cube_xy[1], 1.0755])
axis = np.array([-0.87, 0.49, -0.04])
axis /= np.linalg.norm(axis)
desired = {
    "thumb": center_target + 0.030 * axis,
    "index": center_target - 0.030 * axis,
}

def tip(q, finger):
    return np.asarray(kin.position(q, f"right_{finger}_DP"))

def residual(q):
    return np.concatenate([
        desired[f] - tip(q, f) for f in ("thumb", "index")
    ])

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.55) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.55) for n in joints
])
candidate = dict(q0)

for _ in range(120):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
        break

    J = np.zeros((6, len(joints)))
    for k, name in enumerate(joints):
        probe = dict(candidate)
        delta = 1e-4 if probe[name] + 1e-4 <= upper[k] else -1e-4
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
    for scale in (1.0, 0.5, 0.25, 0.1):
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
predicted = {f: tip(candidate, f) for f in ("thumb", "index")}
predicted_error = max(
    float(np.linalg.norm(predicted[f] - desired[f]))
    for f in predicted
)
predicted_gap = float(np.linalg.norm(
    predicted["thumb"] - predicted["index"]
))

clearance_ok = True
minimum_clearance = float("inf")
maximum_tip_travel = 0.0
initial_tips = {f: tip(q0, f) for f in fingers}

for fraction in np.linspace(0.0, 1.0, 31):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for f in fingers:
        p = tip(check, f)
        if not np.all(np.isfinite(p)):
            clearance_ok = False
            continue
        clearance = float(p[2] - 1.035)
        minimum_clearance = min(minimum_clearance, clearance)
        maximum_tip_travel = max(
            maximum_tip_travel,
            float(np.linalg.norm(p - initial_tips[f]))
        )
        clearance_ok = clearance_ok and clearance >= 0.020

brackets_cube = bool(
    predicted["thumb"][0] < cube_xy[0] - 0.020
    and predicted["index"][0] > cube_xy[0] + 0.020
    and all(
        abs(p[1] - cube_xy[1]) <= 0.023
        and 1.065 <= p[2] <= 1.081
        for p in predicted.values()
    )
)
executed = bool(
    np.isfinite(predicted_error)
    and predicted_error <= 0.004
    and 0.054 <= predicted_gap <= 0.067
    and maximum_tip_travel <= 0.040
    and brackets_cube
    and clearance_ok
)

if executed:
    obs = robot.move_joints(targets, duration=1.8)

qa = obs["joint_pos"]
actual = {f: tip(qa, f) for f in fingers}
midpoint = (actual["thumb"] + actual["index"]) / 2.0

print(json.dumps({
    "phase": (
        "pinch_closed_grasp_unverified"
        if executed else "closure_geometry_rejected"
    ),
    "sim_time": obs["sim_time"],
    "cube_xy_filtered": cube_xy.tolist(),
    "cube_before": cube_before.tolist(),
    "objects_after": obs["perceived_objects"],
    "predicted_tip_error_m": predicted_error,
    "predicted_gap_m": predicted_gap,
    "brackets_cube": brackets_cube,
    "minimum_checked_table_clearance_m": minimum_clearance,
    "desired_tips": {f: p.tolist() for f, p in desired.items()},
    "predicted_tips": {f: p.tolist() for f, p in predicted.items()},
    "actual_tips": {
        f: actual[f].tolist() for f in ("thumb", "index")
    },
    "actual_midpoint": midpoint.tolist(),
    "midpoint_correction_xyz": (center_target - midpoint).tolist(),
    "actual_gap_m": float(np.linalg.norm(
        actual["thumb"] - actual["index"]
    )),
    "actual_tip_error_m": {
        f: float(np.linalg.norm(desired[f] - actual[f]))
        for f in ("thumb", "index")
    },
    "requested_finger_joints": targets,
    "finger_target_minus_actual_rad": {
        n: float(targets[n] - qa[n]) for n in joints
    },
    "minimum_actual_tip_table_clearance_m": min(
        float(p[2] - 1.035) for p in actual.values()
    )
}))
```