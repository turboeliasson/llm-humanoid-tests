from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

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
