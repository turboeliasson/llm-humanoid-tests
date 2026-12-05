from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = list(ARM_JOINTS["right"])
link = "right_hand_C_MC"
center_local = np.array([
    0.07214242856396627, 0.009370128385552474, 0.11038932109871323
])
across_local = np.array([
    -0.288252607358621, -0.013633415395163889, 0.9574573433504072
])

cube = obs["perceived_objects"].get("orange_cube")
if cube is None:
    print("No motion: orange cube is not visible.")
else:
    cube_xy = np.median(np.array([
        [-0.0579, -0.1448],
        [-0.0555, -0.1495],
        [-0.0646, -0.1523],
        [-0.0573, -0.1489],
        [-0.0533, -0.1461],
        [-0.0616, -0.1427],
        cube["position"][:2],
    ]), axis=0)
    goal = np.r_[cube_xy, 1.20]

    def features(q):
        pose = kin.fk(q, link)
        reach = pose[:3, :3] @ center_local
        across = pose[:3, :3] @ across_local
        return np.r_[
            pose[:3, 3] + reach,
            0.08 * across[2],
            0.5 * reach[2],
        ]

    desired = np.r_[goal, 0.0, -0.0425]
    q = dict(q0)
    best_q = dict(q)
    best_error = float("inf")

    for iteration in range(160):
        current = features(q)
        error = desired - current
        error_norm = float(np.linalg.norm(error))
        if error_norm < best_error:
            best_error = error_norm
            best_q = dict(q)
        if error_norm < 0.001:
            break

        jacobian = np.empty((5, len(arm)))
        for column, name in enumerate(arm):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (
                features(perturbed) - current
            ) / 1e-4

        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.008**2 * np.eye(len(arm)),
            jacobian.T @ error,
        )
        step *= min(
            1.0, 0.08 / max(float(np.max(np.abs(step))), 1e-9)
        )
        for name, change in zip(arm, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

    q = best_q
    targets = {name: float(q[name]) for name in arm}
    predicted = features(q)
    checked_links = [
        link, "right_wrist_yaw_link", "right_elbow_link",
        "right_thumb_DP", "right_index_DP", "right_middle_DP",
        "right_ring_DP", "right_pinky_DP",
    ]

    minimum_z = float("inf")
    for fraction in np.linspace(0.0, 1.0, 51):
        sample = dict(q0)
        for name in arm:
            sample[name] += fraction * (targets[name] - q0[name])
        for body in checked_links:
            point = kin.position(sample, body)
            if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                minimum_z = min(minimum_z, float(point[2]))

    relative_tip_heights = {
        finger: float(
            kin.position(q, f"right_{finger}_DP")[2] - predicted[2]
        )
        for finger in ["thumb", "index", "middle", "ring", "pinky"]
    }
    center_error = float(np.linalg.norm(predicted[:3] - goal))
    largest_change = max(abs(targets[n] - q0[n]) for n in arm)
    safe = (
        center_error <= 0.006
        and abs(predicted[3] / 0.08) <= 0.10
        and abs(predicted[4] / 0.5 + 0.085) <= 0.006
        and minimum_z >= 1.105
        and min(relative_tip_heights[f]
                for f in ["middle", "ring", "pinky"]) >= 0.0
        and largest_change <= 1.2
    )

    print("tilt_check", {
        "goal": goal.tolist(),
        "center_error_m": center_error,
        "pinch_axis_vertical_component": float(predicted[3] / 0.08),
        "center_above_base_m": float(predicted[4] / 0.5),
        "relative_tip_heights_m": relative_tip_heights,
        "minimum_link_z_over_table": (
            minimum_z if np.isfinite(minimum_z) else None
        ),
        "largest_joint_change_rad": float(largest_change),
        "safe_to_move": bool(safe),
    })

    if safe:
        obs = robot.move_joints(targets, duration=3.0)
    else:
        print("No motion: tilt or clearance constraints were not satisfied.")

    actual_features = features(obs["joint_pos"])
    print(json.dumps({
        "sim_time": obs["sim_time"],
        "moved": bool(safe),
        "cube": obs["perceived_objects"].get("orange_cube"),
        "cube_xy_estimate": cube_xy.tolist(),
        "actual_reference_center": actual_features[:3].tolist(),
        "actual_center_error_m": (actual_features[:3] - goal).tolist(),
        "actual_pinch_axis_vertical_component": float(
            actual_features[3] / 0.08
        ),
        "actual_center_above_base_m": float(actual_features[4] / 0.5),
        "actual_relative_tip_heights_m": {
            finger: float(
                np.asarray(obs["bodies"][f"right_{finger}_DP"])[2]
                - actual_features[2]
            )
            for finger in ["thumb", "index", "middle", "ring", "pinky"]
        },
        "hand_rotation": kin.fk(
            obs["joint_pos"], link
        )[:3, :3].tolist(),
        "right_bodies": {
            name: np.asarray(position).tolist()
            for name, position in obs["bodies"].items()
            if name.startswith("right_")
        },
        "right_arm_and_hand_joints": {
            name: float(obs["joint_pos"][name])
            for name in arm + [
                joint for finger in HAND_JOINTS["right"].values()
                for joint in finger
            ]
        },
        "proposed_arm_targets": targets,
    }))
