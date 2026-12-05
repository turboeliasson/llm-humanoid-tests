I’ll lower the open hand around the cube, keeping the fingertips clear of the table and checking their actual positions afterward.

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = list(ARM_JOINTS["right"])
link = "right_hand_C_MC"
center_local = np.array([
    0.07214242856396627, 0.009370128385552474, 0.11038932109871323
])
cube = obs["perceived_objects"].get("orange_cube")

if cube is None:
    print("No motion: orange cube is not visible.")
else:
    cube_xy = np.median(np.array([
        [-0.0579, -0.1448], [-0.0555, -0.1495],
        [-0.0646, -0.1523], [-0.0573, -0.1489],
        [-0.0533, -0.1461], [-0.0616, -0.1427],
        [-0.0660, -0.1500], [-0.0664, -0.1480],
        [-0.0622, -0.1558], [-0.0625, -0.1484],
        cube["position"][:2],
    ]), axis=0)

    size = float(cube["size_m"])
    cube_top = 1.035 + size
    physical_goal = np.r_[cube_xy, 1.063]
    correction = np.array([
        0.0031669755056330517,
        0.0006481815129448509,
        0.005516075070485016,
    ])
    geometric_goal = physical_goal + correction
    rotation0 = kin.fk(q0, link)[:3, :3]

    def features(q):
        pose = kin.fk(q, link)
        r = pose[:3, :3]
        return np.r_[
            pose[:3, 3] + r @ center_local,
            0.10 * r[:, 0], 0.10 * r[:, 1],
        ]

    desired = np.r_[
        geometric_goal,
        0.10 * rotation0[:, 0], 0.10 * rotation0[:, 1],
    ]
    q = dict(q0)
    best_q = dict(q)
    best_error = float("inf")

    for iteration in range(140):
        current = features(q)
        error = desired - current
        error_norm = float(np.linalg.norm(error))
        if error_norm < best_error:
            best_error = error_norm
            best_q = dict(q)
        if error_norm < 0.0004:
            break

        jacobian = np.empty((9, len(arm)))
        for column, name in enumerate(arm):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (
                features(perturbed) - current
            ) / 1e-4

        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.006**2 * np.eye(len(arm)),
            jacobian.T @ error,
        )
        step *= min(
            1.0, 0.06 / max(float(np.max(np.abs(step))), 1e-9)
        )
        for name, change in zip(arm, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

    q = best_q
    targets = {name: float(q[name]) for name in arm}
    predicted_center = kin.position(q, link, offset=center_local)
    predicted_rotation = kin.fk(q, link)[:3, :3]
    center_error = float(np.linalg.norm(predicted_center - geometric_goal))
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
        for name in arm:
            sample[name] += fraction * (targets[name] - q0[name])
        for body in checked_links:
            point = kin.position(sample, body)
            if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                minimum_z = min(minimum_z, float(point[2]))

            # Include measured tracking bias when checking the cube approach.
            estimated_point = point - fraction * correction
            if body in fingertips and estimated_point[2] <= cube_top + 0.012:
                outside_xy = np.any(
                    np.abs(estimated_point[:2] - cube_xy) > size / 2 + 0.010
                )
                approach_clear = approach_clear and bool(outside_xy)

    largest_change = max(abs(targets[n] - q0[n]) for n in arm)
    safe = (
        center_error <= 0.003
        and rotation_error <= 0.04
        and minimum_z >= 1.060
        and largest_change <= 0.55
        and approach_clear
    )

    print("final_descent_check", {
        "physical_reference_goal": physical_goal.tolist(),
        "geometric_reference_goal": geometric_goal.tolist(),
        "ik_error_m": center_error,
        "orientation_error_rad": rotation_error,
        "minimum_checked_link_z": minimum_z,
        "open_fingertips_clear_cube": bool(approach_clear),
        "largest_joint_change_rad": float(largest_change),
        "safe_to_move": bool(safe),
    })

    predicted_tips = {
        name: kin.position(q, name) for name in fingertips
    }
    if safe:
        obs = robot.move_joints(targets, duration=2.5)
    else:
        print("No motion: descent clearance or pose checks failed.")

    actual_center = kin.position(
        obs["joint_pos"], link, offset=center_local
    )
    thumb = np.asarray(obs["bodies"]["right_thumb_DP"])
    index = np.asarray(obs["bodies"]["right_index_DP"])

    print(json.dumps({
        "sim_time": obs["sim_time"],
        "moved": bool(safe),
        "cube": obs["perceived_objects"].get("orange_cube"),
        "cube_xy_estimate": cube_xy.tolist(),
        "actual_reference_center": actual_center.tolist(),
        "physical_goal_error_m": (actual_center - physical_goal).tolist(),
        "geometric_goal_error_m": (actual_center - geometric_goal).tolist(),
        "fingertip_midpoint": ((thumb + index) / 2).tolist(),
        "tip_separation_m": float(np.linalg.norm(index - thumb)),
        "fingertip_prediction_errors_m": {
            name: (
                np.asarray(obs["bodies"][name]) - predicted_tips[name]
            ).tolist()
            for name in fingertips
        },
        "hand_rotation": kin.fk(
            obs["joint_pos"], link
        )[:3, :3].tolist(),
        "right_bodies": {
            name: np.asarray(obs["bodies"][name]).tolist()
            for name in checked_links
        },
        "right_arm_and_hand_joints": {
            name: float(obs["joint_pos"][name])
            for name in arm + [
                joint for finger in HAND_JOINTS["right"].values()
                for joint in finger
            ]
        },
    }))
```