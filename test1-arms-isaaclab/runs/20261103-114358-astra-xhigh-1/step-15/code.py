from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

def measure(first):
    readings = [first] + [robot.observe() for _ in range(10)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    return (
        readings[-1],
        np.median(np.asarray(points, dtype=float), axis=0) if points else None,
        points,
    )

obs, cube_before, samples = measure(robot.observe())
if cube_before is None:
    print("No motion: orange cube is not visible.")
else:
    q0 = dict(obs["joint_pos"])
    arm = list(ARM_JOINTS["right"])
    link = "right_hand_C_MC"
    offset = np.array([
        0.07214242851944719, 0.009370128364440598, 0.11038932101870307
    ])
    table_z = 1.035
    size = float(obs["perceived_objects"]["orange_cube"]["size_m"])
    pose0 = kin.fk(q0, link)
    rotation0 = pose0[:3, :3].copy()
    center0 = kin.position(q0, link, offset=offset)
    goal = np.array([
        cube_before[0], cube_before[1], table_z + size / 2 + 0.0015
    ])

    def features(q):
        pose = kin.fk(q, link)
        return np.r_[
            pose[:3, 3] + pose[:3, :3] @ offset,
            0.10 * pose[:3, 0],
            0.10 * pose[:3, 1],
        ]

    desired = np.r_[goal, 0.10 * rotation0[:, 0], 0.10 * rotation0[:, 1]]
    q = dict(q0)
    best_q = dict(q0)
    best_error = float("inf")

    for _ in range(120):
        current = features(q)
        error = desired - current
        norm = float(np.linalg.norm(error))
        if norm < best_error:
            best_error = norm
            best_q = dict(q)
        if norm < 0.0002:
            break
        jacobian = np.empty((9, len(arm)))
        for column, name in enumerate(arm):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (features(perturbed) - current) / 1e-4
        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.006**2 * np.eye(len(arm)),
            jacobian.T @ error,
        )
        step *= min(1.0, 0.04 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(arm, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

    targets = {name: float(best_q[name]) for name in arm}
    predicted_pose = kin.fk(best_q, link)
    position_error = float(np.linalg.norm(
        kin.position(best_q, link, offset=offset) - goal
    ))
    rotation_error = float(np.arccos(np.clip(
        (np.trace(rotation0.T @ predicted_pose[:3, :3]) - 1) / 2, -1, 1
    )))
    tips = [
        f"right_{finger}_DP"
        for finger in ["thumb", "index", "middle", "ring", "pinky"]
    ]
    checked = [link, "right_wrist_yaw_link", "right_elbow_link"] + tips
    minimum_z = float("inf")
    fingers_clear = True

    for fraction in np.linspace(0, 1, 41):
        sample = dict(q0)
        for name, value in targets.items():
            sample[name] += fraction * (value - q0[name])
        for body in checked:
            point = kin.position(sample, body)
            if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                minimum_z = min(minimum_z, float(point[2]))
            if body in tips and point[2] < table_z + size + 0.008:
                fingers_clear = fingers_clear and bool(np.any(
                    np.abs(point[:2] - cube_before[:2]) > size / 2 + 0.008
                ))

    safe = bool(
        np.linalg.norm(goal - center0) <= 0.020
        and position_error <= 0.002
        and rotation_error <= 0.025
        and max(abs(targets[n] - q0[n]) for n in arm) <= 0.20
        and minimum_z >= table_z + 0.023
        and fingers_clear
    )
    print("alignment_correction_check", {
        "cube_median": cube_before.tolist(),
        "reference_before": center0.tolist(),
        "goal": goal.tolist(),
        "position_error_m": position_error,
        "rotation_error_rad": rotation_error,
        "minimum_checked_z_m": minimum_z,
        "open_fingers_clear_cube": bool(fingers_clear),
        "safe_to_move": safe,
    })

    if safe:
        obs = robot.move_joints(targets, duration=2.0)
    else:
        print("No motion: alignment correction failed geometric checks.")

    obs, cube_after, samples_after = measure(obs)
    actual_center = kin.position(obs["joint_pos"], link, offset=offset)
    thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
    index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)
    print(json.dumps({
        "moved": safe,
        "sim_time": float(obs["sim_time"]),
        "cube_after_median": cube_after.tolist() if cube_after is not None else None,
        "cube_samples_after": samples_after,
        "actual_closed_reference_center": actual_center.tolist(),
        "actual_minus_goal_m": (actual_center - goal).tolist(),
        "cube_displacement_m": (
            (cube_after - cube_before).tolist() if cube_after is not None else None
        ),
        "actual_tip_gap_m": float(np.linalg.norm(index - thumb)),
        "right_fingertips": {
            name: np.asarray(obs["bodies"][name]).tolist() for name in tips
        },
        "hand_pose": kin.fk(obs["joint_pos"], link).tolist(),
        "arm_targets": targets,
        "arm_tracking_error_rad": {
            name: float(obs["joint_pos"][name] - targets[name]) for name in arm
        },
        "right_finger_joints": {
            name: float(obs["joint_pos"][name])
            for names in HAND_JOINTS["right"].values() for name in names
        },
    }))
