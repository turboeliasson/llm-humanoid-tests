from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

def measure_cube(first):
    readings = [first] + [robot.observe() for _ in range(8)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    center = np.median(np.asarray(points, dtype=float), axis=0) if points else None
    return readings[-1], center, points

obs, cube_before, samples_before = measure_cube(robot.observe())

if cube_before is None:
    print("No motion: cube is not visible.")
else:
    q0 = dict(obs["joint_pos"])
    arm = list(ARM_JOINTS["right"])
    link = "right_hand_C_MC"
    center_local = np.array([
        0.07214242851944719,
        0.009370128364440598,
        0.11038932101870307,
    ])
    table_z = 1.035
    size = float(obs["perceived_objects"]["orange_cube"]["size_m"])
    cube_top = table_z + size

    pose0 = kin.fk(q0, link)
    rotation0 = pose0[:3, :3].copy()
    center_before = kin.position(q0, link, offset=center_local)
    goal = np.array([
        cube_before[0],
        cube_before[1],
        table_z + size / 2 + 0.001,
    ])

    def features(q):
        pose = kin.fk(q, link)
        rotation = pose[:3, :3]
        return np.r_[
            pose[:3, 3] + rotation @ center_local,
            0.10 * rotation[:, 0],
            0.10 * rotation[:, 1],
        ]

    desired = np.r_[
        goal, 0.10 * rotation0[:, 0], 0.10 * rotation0[:, 1]
    ]
    q = dict(q0)
    best_q = dict(q0)
    best_error = float("inf")

    for _ in range(140):
        current = features(q)
        error = desired - current
        error_norm = float(np.linalg.norm(error))
        if error_norm < best_error:
            best_error = error_norm
            best_q = dict(q)
        if error_norm < 0.0003:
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
        step *= min(1.0, 0.05 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(arm, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

    targets = {name: float(best_q[name]) for name in arm}
    predicted_center = kin.position(best_q, link, offset=center_local)
    predicted_rotation = kin.fk(best_q, link)[:3, :3]
    position_error = float(np.linalg.norm(predicted_center - goal))
    rotation_error = float(np.arccos(np.clip(
        (np.trace(rotation0.T @ predicted_rotation) - 1.0) / 2.0,
        -1.0, 1.0,
    )))

    fingertips = [
        f"right_{finger}_DP"
        for finger in ["thumb", "index", "middle", "ring", "pinky"]
    ]
    checked_links = [
        link, "right_wrist_yaw_link", "right_elbow_link"
    ] + fingertips
    minimum_z = float("inf")
    approach_clear = True

    for fraction in np.linspace(0.0, 1.0, 51):
        sample = dict(q0)
        for name, target in targets.items():
            sample[name] += fraction * (target - q0[name])

        for body in checked_links:
            point = kin.position(sample, body)
            if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                minimum_z = min(minimum_z, float(point[2]))

            if body in fingertips and point[2] <= cube_top + 0.010:
                outside_cube = np.any(
                    np.abs(point[:2] - cube_before[:2]) > size / 2 + 0.008
                )
                approach_clear = approach_clear and bool(outside_cube)

    largest_change = max(abs(targets[n] - q0[n]) for n in arm)
    safe = (
        position_error <= 0.002
        and rotation_error <= 0.025
        and minimum_z >= table_z + 0.023
        and largest_change <= 0.50
        and np.linalg.norm(goal - center_before) <= 0.045
        and approach_clear
    )
    print("recenter_check", {
        "cube_median": cube_before.tolist(),
        "reference_before": center_before.tolist(),
        "reference_goal": goal.tolist(),
        "position_error_m": position_error,
        "orientation_error_rad": rotation_error,
        "minimum_checked_link_z_m": minimum_z,
        "open_fingertips_clear_cube": bool(approach_clear),
        "largest_joint_change_rad": float(largest_change),
        "safe_to_move": bool(safe),
    })

    if safe:
        # Keep the existing open-finger targets during this arm motion.
        obs = robot.move_joints(targets, duration=2.5)
    else:
        print("No motion: recentering clearance or pose checks failed.")

    obs, cube_after, samples_after = measure_cube(obs)
    actual_center = kin.position(
        obs["joint_pos"], link, offset=center_local
    )
    goal_error = actual_center - goal
    thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
    index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)

    print(json.dumps({
        "moved": bool(safe),
        "sim_time": float(obs["sim_time"]),
        "cube_after_median": (
            cube_after.tolist() if cube_after is not None else None
        ),
        "cube_samples_after": samples_after,
        "cube_displacement_m": (
            (cube_after - cube_before).tolist()
            if cube_after is not None else None
        ),
        "actual_closed_reference_center": actual_center.tolist(),
        "reference_goal_error_m": goal_error.tolist(),
        "correction_needed_before_closing": bool(
            np.linalg.norm(goal_error) > 0.006
        ),
        "actual_open_tip_gap_m": float(np.linalg.norm(index - thumb)),
        "right_fingertips": {
            name: np.asarray(obs["bodies"][name]).tolist()
            for name in fingertips
        },
        "hand_pose": kin.fk(obs["joint_pos"], link).tolist(),
        "arm_targets": targets,
        "arm_actual_minus_target_rad": {
            name: float(obs["joint_pos"][name] - targets[name])
            for name in arm
        },
        "right_finger_joints": {
            name: float(obs["joint_pos"][name])
            for joints in HAND_JOINTS["right"].values()
            for name in joints
        },
    }))
