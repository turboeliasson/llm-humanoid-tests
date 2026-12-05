# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 12 of at most 20.

(Turns 1-5 are omitted; their effects are in the observation.)

# Your earlier turns

## Turn 6

```python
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
```

Output:
```
eck {'goal': [-0.0573, -0.1461, 1.2], 'center_error_m': 0.0006261517479185281, 'pinch_axis_vertical_component': 0.0009729802213541972, 'center_above_base_m': -0.08482921507479732, 'relative_tip_heights_m': {'thumb': 0.011339170399481624, 'index': 0.010095106695963363, 'middle': 0.03289440029226731, 'ring': 0.023861236472067615, 'pinky': 0.014707373740604712}, 'minimum_link_z_over_table': 1.163510568850483, 'largest_joint_change_rad': 0.6242927767069822, 'safe_to_move': True}
{"sim_time": 13.5, "moved": true, "cube": {"position": [-0.066, -0.15, 1.0634], "size_m": 0.05, "source": "vision estimate (noisy)"}, "cube_xy_estimate": [-0.0573, -0.1461], "actual_reference_center": [-0.059360142176592495, -0.14516113957557164, 1.1942665016639529], "actual_center_error_m": [-0.0020601421765924985, 0.0009388604244283671, -0.005733498336047083], "actual_pinch_axis_vertical_component": -0.013286077375366245, "actual_center_above_base_m": -0.08604685541912031, "actual_relative_tip_heights_m": {"thumb": 0.011833498336047077, "index": 0.00943349833604712, "middle": 0.03343349833604714, "ring": 0.02443349833604702, "pinky": 0.015433498336047125}, "hand_rotation": [[-0.21672525597624406, 0.1522360557472075, 0.9642896442658522], [0.48099751403000046, 0.876200872258666, -0.030224475993881124], [-0.8495126313968415, 0.45727056636854835, -0.26311997138039134]], "right_bodies": {"right_hand_C_MC": [-0.1516, -0.1848, 1.2804], "right_thumb_DP": [-0.0783, -0.1075, 1.2061], "right_index_DP": [-0.0109, -0.16, 1.2037], "right_middle_DP": [-0.0951, -0.1699, 1.2277], "right_ring_DP": [-0.1043, -0.1866, 1.2187], "right_pinky_DP": [-0.1134, -0.2003, 1.2097], "right_elbow_link": [-0.4138, -0.2684, 1.3702], "right_wrist_yaw_link": [-0.2077, -0.1828, 1.2958]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.6135, "right_shoulder_roll_joint": -0.7978, "right_shoulder_yaw_joint": 1.2358, "right_elbow_joint": 0.5018, "right_wrist_roll_joint": 0.5727, "right_wrist_pitch_joint": 0.5762, "right_wrist_yaw_joint": -0.2223, "right_thumb_CMC_FE": 1.404, "right_thumb_CMC_AA": 0.1337, "right_thumb_MCP_FE": -0.4933, "right_thumb_MCP_AA": 0.0736, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5514, "right_index_MCP_AA": 0.2914, "right_index_PIP": 0.2502, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}, "proposed_arm_targets": {"right_shoulder_pitch_joint": -1.6201176896268947, "right_shoulder_roll_joint": -0.7997363069900587, "right_shoulder_yaw_joint": 1.2338927767069823, "right_elbow_joint": 0.5016211444579031, "right_wrist_roll_joint": 0.5684409582013127, "right_wrist_pitch_joint": 0.575999915599823, "right_wrist_yaw_joint": -0.22591788529713294}}
```

## Turn 7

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
        [-0.0579, -0.1448],
        [-0.0555, -0.1495],
        [-0.0646, -0.1523],
        [-0.0573, -0.1489],
        [-0.0533, -0.1461],
        [-0.0616, -0.1427],
        [-0.0660, -0.1500],
        [-0.0664, -0.1480],
        cube["position"][:2],
    ]), axis=0)

    physical_goal = np.r_[cube_xy, 1.115]
    tracking_correction = np.array([
        0.0020601421765924985,
        -0.0009388604244283671,
        0.005733498336047083,
    ])
    geometric_goal = physical_goal + tracking_correction
    rotation0 = kin.fk(q0, link)[:3, :3]

    def features(q):
        pose = kin.fk(q, link)
        rotation = pose[:3, :3]
        center = pose[:3, 3] + rotation @ center_local
        return np.r_[center, 0.10 * rotation[:, 0],
                     0.10 * rotation[:, 1]]

    desired = np.r_[
        geometric_goal, 0.10 * rotation0[:, 0],
        0.10 * rotation0[:, 1],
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
        if error_norm < 0.0005:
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
        step *= min(1.0, 0.08 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(arm, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

    q = best_q
    targets = {name: float(q[name]) for name in arm}
    predicted_center = kin.position(q, link, offset=center_local)
    predicted_rotation = kin.fk(q, link)[:3, :3]
    rotation_error = float(np.arccos(np.clip(
        (np.trace(rotation0.T @ predicted_rotation) - 1.0) / 2.0,
        -1.0, 1.0,
    )))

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

    center_error = float(np.linalg.norm(predicted_center - geometric_goal))
    largest_change = max(abs(targets[n] - q0[n]) for n in arm)
    safe = (
        center_error <= 0.004
        and rotation_error <= 0.06
        and minimum_z >= 1.095
        and largest_change <= 0.8
    )

    print("descent_check", {
        "physical_center_goal": physical_goal.tolist(),
        "geometric_center_goal": geometric_goal.tolist(),
        "ik_center_error_m": center_error,
        "orientation_error_rad": rotation_error,
        "minimum_link_z_over_table": (
            minimum_z if np.isfinite(minimum_z) else None
        ),
        "largest_joint_change_rad": float(largest_change),
        "safe_to_move": bool(safe),
    })

    if safe:
        obs = robot.move_joints(targets, duration=2.5)
    else:
        print("No motion: descent constraints were not satisfied.")

    actual_center = kin.position(
        obs["joint_pos"], link, offset=center_local
    )
    print(json.dumps({
        "sim_time": obs["sim_time"],
        "moved": bool(safe),
        "cube": obs["perceived_objects"].get("orange_cube"),
        "cube_xy_estimate": cube_xy.tolist(),
        "actual_reference_center": actual_center.tolist(),
        "physical_goal_error_m": (actual_center - physical_goal).tolist(),
        "geometric_goal_error_m": (actual_center - geometric_goal).tolist(),
        "hand_rotation": kin.fk(obs["joint_pos"], link)[:3, :3].tolist(),
        "right_bodies": {
            name: np.asarray(obs["bodies"][name]).tolist()
            for name in checked_links
        },
        "arm_tracking_error_rad": {
            name: float(obs["joint_pos"][name] - targets[name])
            for name in arm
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

Output:
```
descent_check {'physical_center_goal': [-0.0579, -0.1489, 1.115], 'geometric_center_goal': [-0.0558398578234075, -0.14983886042442837, 1.120733498336047], 'ik_center_error_m': 0.0004359486584215121, 'orientation_error_rad': 0.0005656878950275947, 'minimum_link_z_over_table': 1.13012326051608, 'largest_joint_change_rad': 0.311920990327927, 'safe_to_move': True}
{"sim_time": 16.0, "moved": true, "cube": {"position": [-0.0622, -0.1558, 1.0688], "size_m": 0.05, "source": "vision estimate (noisy)"}, "cube_xy_estimate": [-0.0579, -0.1489], "actual_reference_center": [-0.05900683332904055, -0.15048704193737322, 1.115217423265562], "physical_goal_error_m": [-0.0011068333290405533, -0.001587041937373218, 0.0002174232655620667], "geometric_goal_error_m": [-0.0031669755056330517, -0.0006481815129448509, -0.005516075070485016], "hand_rotation": [[-0.22762181014758517, 0.16026404953806958, 0.9604706753790792], [0.4803048982626055, 0.8765020657376075, -0.03242576138520186], [-0.847051162692723, 0.4539380125766794, -0.2764865423154368]], "right_bodies": {"right_hand_C_MC": [-0.1501, -0.1898, 1.2026], "right_wrist_yaw_link": [-0.206, -0.1877, 1.2188], "right_elbow_link": [-0.4122, -0.2439, 1.3261], "right_thumb_DP": [-0.0777, -0.1127, 1.1272], "right_index_DP": [-0.0105, -0.1654, 1.124], "right_middle_DP": [-0.0943, -0.1752, 1.1491], "right_ring_DP": [-0.1036, -0.1918, 1.1403], "right_pinky_DP": [-0.1129, -0.2055, 1.1314]}, "arm_tracking_error_rad": {"right_shoulder_pitch_joint": 0.006396855976875893, "right_shoulder_roll_joint": 0.0018056465365184904, "right_shoulder_yaw_joint": 0.0017082040184177583, "right_elbow_joint": -2.0990327927017383e-05, "right_wrist_roll_joint": 0.0026688763912459113, "right_wrist_pitch_joint": 0.004510466632636101, "right_wrist_yaw_joint": 0.004011563128331175}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.4862, "right_shoulder_roll_joint": -0.6381, "right_shoulder_yaw_joint": 1.2633, "right_elbow_joint": 0.8137, "right_wrist_roll_joint": 0.5163, "right_wrist_pitch_joint": 0.3328, "right_wrist_yaw_joint": -0.2537, "right_thumb_CMC_FE": 1.404, "right_thumb_CMC_AA": 0.1338, "right_thumb_MCP_FE": -0.4933, "right_thumb_MCP_AA": 0.0736, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5514, "right_index_MCP_AA": 0.2914, "right_index_PIP": 0.2502, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 8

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

Output:
```
final_descent_check {'physical_reference_goal': [-0.0616, -0.1484, 1.063], 'geometric_reference_goal': [-0.05843302449436695, -0.14775181848705515, 1.068516075070485], 'ik_error_m': 0.00012536806754300095, 'orientation_error_rad': 0.0, 'minimum_checked_link_z': 1.0773105869696464, 'open_fingertips_clear_cube': True, 'largest_joint_change_rad': 0.5060973990754633, 'safe_to_move': True}
{"sim_time": 18.5, "moved": true, "cube": {"position": [-0.0716, -0.1497, 1.0625], "size_m": 0.05, "source": "vision estimate (noisy)"}, "cube_xy_estimate": [-0.0616, -0.1484], "actual_reference_center": [-0.059438074726314516, -0.14872911842705383, 1.0702880452758754], "physical_goal_error_m": [0.002161925273685486, -0.0003291184270538261, 0.007288045275875454], "geometric_goal_error_m": [-0.0010050502319475657, -0.000977299939998677, 0.0017719702053904385], "fingertip_midpoint": [-0.04385, -0.13695000000000002, 1.0814], "tip_separation_m": 0.08484161714630385, "fingertip_prediction_errors_m": {"right_thumb_DP": [0.0005455547375762537, -0.00023684848677361925, 0.00306585399346182], "right_index_DP": [-0.0009642726727621814, -0.0010128137570829254, 0.001889413030353504], "right_middle_DP": [-0.0011341687027022207, -0.001037913672977342, 0.0015442757642019078], "right_ring_DP": [-0.0010896102671916347, -0.0007775310607268382, 0.0015286081798042694], "right_pinky_DP": [-0.0011117082458511202, -0.0007641712613711271, 0.00153155543666883]}, "hand_rotation": [[-0.2229764821398952, 0.16128660876653117, 0.9613887297206587], [0.4794542188557039, 0.8768323098651006, -0.035900553851168665], [-0.8487669270155926, 0.4529369561922988, -0.27284247645126]], "right_bodies": {"right_hand_C_MC": [-0.151, -0.1875, 1.1573], "right_wrist_yaw_link": [-0.2069, -0.1853, 1.1734], "right_elbow_link": [-0.4118, -0.193, 1.2983], "right_thumb_DP": [-0.0767, -0.1102, 1.0836], "right_index_DP": [-0.011, -0.1637, 1.0792], "right_middle_DP": [-0.095, -0.1734, 1.104], "right_ring_DP": [-0.1043, -0.1898, 1.0952], "right_pinky_DP": [-0.1136, -0.2035, 1.0863]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.4441, "right_shoulder_roll_joint": -0.3919, "right_shoulder_yaw_joint": 1.2821, "right_elbow_joint": 1.3197, "right_wrist_roll_joint": 0.4815, "right_wrist_pitch_joint": 0.034, "right_wrist_yaw_joint": -0.2173, "right_thumb_CMC_FE": 1.3853, "right_thumb_CMC_AA": 0.1452, "right_thumb_MCP_FE": -0.4956, "right_thumb_MCP_AA": 0.0818, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5514, "right_index_MCP_AA": 0.2914, "right_index_PIP": 0.2502, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5708, "right_middle_MCP_AA": 0.3113, "right_middle_PIP": 1.7453, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 9

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube = obs["perceived_objects"].get("orange_cube")
table_z = 1.035
center_local = np.array([
    0.07214242856396627, 0.009370128385552474, 0.11038932109871323
])

if cube is None:
    print("No motion: orange cube is not visible.")
else:
    reference = {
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

    fraction = 0.45
    targets = {
        name: float(np.clip(
            q0[name] + fraction * (value - q0[name]),
            *kin.limits[name]
        ))
        for name, value in reference.items()
    }
    predicted_q = dict(q0)
    predicted_q.update(targets)

    tip_links = ["right_thumb_DP", "right_index_DP"]
    predicted_tips = {
        name: kin.position(predicted_q, name) for name in tip_links
    }
    predicted_gap = float(np.linalg.norm(
        predicted_tips["right_index_DP"]
        - predicted_tips["right_thumb_DP"]
    ))

    # Geometry checks provide clearance, not evidence of contact or grip.
    minimum_tip_z = float("inf")
    for amount in np.linspace(0.0, 1.0, 31):
        sample = dict(q0)
        for name, value in targets.items():
            sample[name] += amount * (value - q0[name])
        for name in tip_links:
            minimum_tip_z = min(
                minimum_tip_z, float(kin.position(sample, name)[2])
            )

    maximum_tip_motion = max(
        float(np.linalg.norm(predicted_tips[name] - kin.position(q0, name)))
        for name in tip_links
    )
    safe = (
        minimum_tip_z >= table_z + 0.018
        and predicted_gap >= 0.045
        and maximum_tip_motion <= 0.030
    )
    print("partial_closure_check", {
        "reference_interpolation_fraction": fraction,
        "predicted_tip_gap_m": predicted_gap,
        "minimum_tip_z_m": minimum_tip_z,
        "maximum_tip_motion_m": maximum_tip_motion,
        "safe_to_move": bool(safe),
    })

    before_cube = np.asarray(cube["position"], dtype=float)
    if safe:
        obs = robot.move_joints(targets, duration=1.2)
    else:
        print("No motion: partial closure exceeded clearance or step limits.")

    thumb = np.asarray(obs["bodies"]["right_thumb_DP"])
    index = np.asarray(obs["bodies"]["right_index_DP"])
    after_cube = obs["perceived_objects"].get("orange_cube")
    actual_center = kin.position(
        obs["joint_pos"], "right_hand_C_MC", offset=center_local
    )

    print(json.dumps({
        "sim_time": obs["sim_time"],
        "moved": bool(safe),
        "cube_before": before_cube.tolist(),
        "cube_after": after_cube,
        "apparent_cube_displacement_m": (
            (np.asarray(after_cube["position"]) - before_cube).tolist()
            if after_cube is not None else None
        ),
        "actual_reference_center": actual_center.tolist(),
        "actual_tip_midpoint": ((thumb + index) / 2).tolist(),
        "actual_tip_gap_m": float(np.linalg.norm(index - thumb)),
        "finger_targets": targets,
        "finger_actual_minus_target_rad": {
            name: float(obs["joint_pos"][name] - value)
            for name, value in targets.items()
        },
        "actual_minus_predicted_tip_m": {
            name: (
                np.asarray(obs["bodies"][name]) - predicted_tips[name]
            ).tolist()
            for name in tip_links
        },
        "hand_rotation": kin.fk(
            obs["joint_pos"], "right_hand_C_MC"
        )[:3, :3].tolist(),
        "right_bodies": {
            name: np.asarray(position).tolist()
            for name, position in obs["bodies"].items()
            if name.startswith("right_")
        },
        "right_arm_and_hand_joints": {
            name: float(obs["joint_pos"][name])
            for name in list(ARM_JOINTS["right"]) + [
                joint for finger in HAND_JOINTS["right"].values()
                for joint in finger
            ]
        },
    }))
```

Output:
```
890025694033571, 'minimum_tip_z_m': 1.0727042284381938, 'maximum_tip_motion_m': 0.01789379165659607, 'safe_to_move': True}
{"sim_time": 19.7, "moved": true, "cube_before": [-0.0671, -0.1533, 1.0637], "cube_after": {"position": [-0.0603, -0.1403, 1.0599], "size_m": 0.05, "source": "vision estimate (noisy)"}, "apparent_cube_displacement_m": [0.006800000000000007, 0.012999999999999984, -0.0038000000000000256], "actual_reference_center": [-0.05924463677467069, -0.14525384246498166, 1.0712012680405676], "actual_tip_midpoint": [-0.0514, -0.1339, 1.0768], "actual_tip_gap_m": 0.06511651096304225, "finger_targets": {"right_thumb_CMC_FE": 1.603415, "right_thumb_CMC_AA": 0.20136, "right_thumb_MCP_FE": -0.49307999999999996, "right_thumb_MCP_AA": 0.044989999999999995, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7307699999999999, "right_index_MCP_AA": 0.29077, "right_index_PIP": 0.38511, "right_index_DIP": 0.03}, "finger_actual_minus_target_rad": {"right_thumb_CMC_FE": -0.09731500000000004, "right_thumb_CMC_AA": -0.02916000000000002, "right_thumb_MCP_FE": -0.030120000000000036, "right_thumb_MCP_AA": 0.03381, "right_thumb_IP": 0.0, "right_index_MCP_FE": 0.0005300000000000304, "right_index_MCP_AA": 0.0006300000000000194, "right_index_PIP": -0.00020999999999998797, "right_index_DIP": 0.0}, "actual_minus_predicted_tip_m": {"right_thumb_DP": [-0.001538165223399418, 0.01162697812077744, 0.00477033471977073], "right_index_DP": [0.00021598689649133043, 0.003704028581258234, 0.0008957715618063133]}, "hand_rotation": [[-0.22515507978944135, 0.15432348773365182, 0.9620237126824674], [0.4815437576238873, 0.8759804873213637, -0.02781889204306354], [-0.8470070575256824, 0.4569930010867701, -0.2715449167997145]], "right_bodies": {"right_hand_C_MC": [-0.1507, -0.1851, 1.158], "right_thumb_DP": [-0.0772, -0.1143, 1.08], "right_index_DP": [-0.0256, -0.1535, 1.0736], "right_middle_DP": [-0.0948, -0.1718, 1.1046], "right_ring_DP": [-0.1039, -0.1868, 1.0959], "right_pinky_DP": [-0.113, -0.2005, 1.0869], "right_elbow_link": [-0.4116, -0.1921, 1.2985], "right_wrist_yaw_link": [-0.2066, -0.1833, 1.1739]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.4446, "right_shoulder_roll_joint": -0.3905, "right_shoulder_yaw_joint": 1.282, "right_elbow_joint": 1.3192, "right_wrist_roll_joint": 0.4827, "right_wrist_pitch_joint": 0.029, "right_wrist_yaw_joint": -0.2157, "right_thumb_CMC_FE": 1.5061, "right_thumb_CMC_AA": 0.1722, "right_thumb_MCP_FE": -0.5232, "right_thumb_MCP_AA": 0.0788, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7313, "right_index_MCP_AA": 0.2914, "right_index_PIP": 0.3849, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5708, "right_middle_MCP_AA": 0.3477, "right_middle_PIP": 1.7453, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 10

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_before = obs["perceived_objects"].get("orange_cube")

targets = {
    "right_thumb_CMC_FE": 1.603415,
    "right_thumb_CMC_AA": 0.20136,
    "right_thumb_MCP_FE": -0.49308,
    "right_thumb_MCP_AA": 0.04499,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.90,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.51,
    "right_index_DIP": 0.03,
}
targets = {
    name: float(np.clip(value, *kin.limits[name]))
    for name, value in targets.items()
}
tips = ["right_thumb_DP", "right_index_DP"]
predicted_q = dict(q0)
predicted_q.update(targets)
predicted_tips = {
    name: kin.position(predicted_q, name) for name in tips
}

minimum_z = float("inf")
maximum_tip_motion = 0.0
for fraction in np.linspace(0.0, 1.0, 31):
    sample = dict(q0)
    for name, target in targets.items():
        sample[name] += fraction * (target - q0[name])
    for name in tips:
        point = kin.position(sample, name)
        minimum_z = min(minimum_z, float(point[2]))
        maximum_tip_motion = max(
            maximum_tip_motion,
            float(np.linalg.norm(point - kin.position(q0, name))),
        )

predicted_gap = float(np.linalg.norm(
    predicted_tips[tips[1]] - predicted_tips[tips[0]]
))
safe = (
    cube_before is not None
    and minimum_z >= 1.053
    and maximum_tip_motion <= 0.025
    and predicted_gap >= 0.030
)

print("closure_check", {
    "minimum_tip_z_m": minimum_z,
    "maximum_tip_motion_m": maximum_tip_motion,
    "predicted_tip_gap_m": predicted_gap,
    "safe_to_move": bool(safe),
})

if safe:
    obs = robot.move_joints(targets, duration=1.2)
else:
    print("No motion: closure checks failed.")

actual_tips = {
    name: np.asarray(obs["bodies"][name], dtype=float)
    for name in tips
}
cube_after = obs["perceived_objects"].get("orange_cube")
residuals = {
    name: float(obs["joint_pos"][name] - target)
    for name, target in targets.items()
}
state = {
    "moved": bool(safe),
    "sim_time": obs["sim_time"],
    "cube_before": cube_before,
    "cube_after": cube_after,
    "actual_fingertips": {
        name: point.tolist() for name, point in actual_tips.items()
    },
    "actual_tip_gap_m": float(np.linalg.norm(
        actual_tips[tips[1]] - actual_tips[tips[0]]
    )),
    "actual_tip_midpoint": (
        (actual_tips[tips[0]] + actual_tips[tips[1]]) / 2
    ).tolist(),
    "finger_targets": targets,
    "actual_minus_target_rad": residuals,
    "actual_minus_predicted_tip_m": {
        name: (actual_tips[name] - predicted_tips[name]).tolist()
        for name in tips
    },
    "hand_base": np.asarray(
        obs["bodies"]["right_hand_C_MC"]
    ).tolist(),
    "hand_rotation": kin.fk(
        obs["joint_pos"], "right_hand_C_MC"
    )[:3, :3].tolist(),
    "right_arm_and_hand_joints": {
        name: float(obs["joint_pos"][name])
        for name in list(ARM_JOINTS["right"]) + [
            joint
            for finger in HAND_JOINTS["right"].values()
            for joint in finger
        ]
    },
}
print(json.dumps(state))

if safe:
    assessment = jev.ask(
        {
            "measurements": state,
            "table_z_m": 1.035,
            "vision_noise_m": 0.005,
            "force_or_contact_sensors_available": False,
            "previous_thumb_FE_actual_minus_target_rad": -0.097315,
            "previous_index_FE_actual_minus_target_rad": 0.00053,
        },
        {
            "opposing_contact": (
                "noul",
                "Do the fingertip positions and joint tracking residuals "
                "suggest opposing thumb-index contact sufficient to attempt "
                "a slow 2 cm verification lift, without assuming grip success?"
            )
        },
    )
    print("contact_assessment", assessment)
```

Output:
```
closure_check {'minimum_tip_z_m': 1.0709899731430268, 'maximum_tip_motion_m': 0.016185539710247977, 'predicted_tip_gap_m': 0.04385944888201328, 'safe_to_move': True}
{"moved": true, "sim_time": 20.9, "cube_before": {"position": [-0.0669, -0.1472, 1.0618], "size_m": 0.05, "source": "vision estimate (noisy)"}, "cube_after": {"position": [-0.0553, -0.1547, 1.0674], "size_m": 0.05, "source": "vision estimate (noisy)"}, "actual_fingertips": {"right_thumb_DP": [-0.0773, -0.1153, 1.0797], "right_index_DP": [-0.0313, -0.151, 1.0732]}, "actual_tip_gap_m": 0.05858958951895807, "actual_tip_midpoint": [-0.0543, -0.13315, 1.07645], "finger_targets": {"right_thumb_CMC_FE": 1.603415, "right_thumb_CMC_AA": 0.20136, "right_thumb_MCP_FE": -0.49308, "right_thumb_MCP_AA": 0.04499, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.9, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.51, "right_index_DIP": 0.03}, "actual_minus_target_rad": {"right_thumb_CMC_FE": -0.083515, "right_thumb_CMC_AA": -0.034660000000000024, "right_thumb_MCP_FE": -0.030319999999999958, "right_thumb_MCP_AA": 0.027509999999999993, "right_thumb_IP": 0.0, "right_index_MCP_FE": -0.1068, "right_index_MCP_AA": -0.008299999999999974, "right_index_PIP": -0.044300000000000006, "right_index_DIP": -0.006099999999999998}, "actual_minus_predicted_tip_m": {"right_thumb_DP": [-0.0016611789115921344, 0.007290336452211346, 0.0034823770194372106], "right_index_DP": [0.009566596133891603, -0.0021948718239820086, 0.002210026856973135]}, "hand_base": [-0.1504, -0.1852, 1.1584], "hand_rotation": [[-0.2215515028474937, 0.15421268576308872, 0.9628777446330342], [0.48167177336911815, 0.8758569010397836, -0.02944634795848262], [-0.8478840665356276, 0.4572672003624242, -0.2683272588463979]], "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.4453, "right_shoulder_roll_joint": -0.3909, "right_shoulder_yaw_joint": 1.2819, "right_elbow_joint": 1.3194, "right_wrist_roll_joint": 0.4829, "right_wrist_pitch_joint": 0.0289, "right_wrist_yaw_joint": -0.2188, "right_thumb_CMC_FE": 1.5199, "right_thumb_CMC_AA": 0.1667, "right_thumb_MCP_FE": -0.5234, "right_thumb_MCP_AA": 0.0725, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7932, "right_index_MCP_AA": 0.2817, "right_index_PIP": 0.4657, "right_index_DIP": 0.0239, "right_middle_MCP_FE": 1.5709, "right_middle_MCP_AA": 0.3197, "right_middle_PIP": 1.7453, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
contact_assessment {'opposing_contact': 0.52}
```

## Turn 11

```python
import json

link = "right_hand_C_MC"
arm = list(ARM_JOINTS["right"])
tip_links = [
    f"right_{finger}_DP"
    for finger in ["thumb", "index", "middle", "ring", "pinky"]
]

def sample_cube(first):
    observations = [first] + [robot.observe() for _ in range(4)]
    positions = [
        item["perceived_objects"]["orange_cube"]["position"]
        for item in observations
        if "orange_cube" in item["perceived_objects"]
    ]
    estimate = (
        np.median(np.asarray(positions, dtype=float), axis=0)
        if positions else None
    )
    return observations[-1], estimate, positions

obs, cube_before, samples_before = sample_cube(robot.observe())
q0 = dict(obs["joint_pos"])
pose0 = kin.fk(q0, link)
base0 = pose0[:3, 3].copy()
rotation0 = pose0[:3, :3].copy()
goal = base0 + np.array([0.0, 0.0, 0.020])

def features(q):
    pose = kin.fk(q, link)
    return np.r_[
        pose[:3, 3],
        0.10 * pose[:3, 0],
        0.10 * pose[:3, 1],
    ]

desired = np.r_[
    goal, 0.10 * rotation0[:, 0], 0.10 * rotation0[:, 1]
]
q = dict(q0)
best_q = dict(q0)
best_error = float("inf")

for _ in range(120):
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
predicted_pose = kin.fk(best_q, link)
position_error = float(np.linalg.norm(predicted_pose[:3, 3] - goal))
rotation_error = float(np.arccos(np.clip(
    (np.trace(rotation0.T @ predicted_pose[:3, :3]) - 1.0) / 2.0,
    -1.0, 1.0,
)))

checked_links = [link, "right_wrist_yaw_link", "right_elbow_link"] + tip_links
minimum_z = float("inf")
for fraction in np.linspace(0.0, 1.0, 31):
    sample = dict(q0)
    for name, target in targets.items():
        sample[name] += fraction * (target - q0[name])
    for body in checked_links:
        point = kin.position(sample, body)
        if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
            minimum_z = min(minimum_z, float(point[2]))

largest_change = max(abs(targets[name] - q0[name]) for name in arm)
safe = (
    cube_before is not None
    and position_error <= 0.002
    and rotation_error <= 0.025
    and minimum_z >= 1.055
    and largest_change <= 0.35
)
print("verification_lift_check", {
    "position_error_m": position_error,
    "orientation_error_rad": rotation_error,
    "minimum_checked_link_z_m": minimum_z,
    "largest_joint_change_rad": float(largest_change),
    "safe_to_move": bool(safe),
})

start_time = float(obs["sim_time"])
if safe:
    # Omitted finger joints retain their existing commanded grip targets.
    obs = robot.move_joints(targets, duration=2.0)
else:
    print("No motion: verification lift checks failed.")

obs, cube_after, samples_after = sample_cube(obs)
pose_after = kin.fk(obs["joint_pos"], link)
hand_displacement = pose_after[:3, 3] - base0
thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)
cube_displacement = (
    cube_after - cube_before
    if cube_before is not None and cube_after is not None else None
)

state = {
    "moved": bool(safe),
    "sim_time": float(obs["sim_time"]),
    "elapsed_s": float(obs["sim_time"]) - start_time,
    "cube_before_median": (
        cube_before.tolist() if cube_before is not None else None
    ),
    "cube_after_median": (
        cube_after.tolist() if cube_after is not None else None
    ),
    "cube_samples_before": samples_before,
    "cube_samples_after": samples_after,
    "hand_displacement_m": hand_displacement.tolist(),
    "hand_goal_error_m": (pose_after[:3, 3] - goal).tolist(),
    "cube_displacement_m": (
        cube_displacement.tolist() if cube_displacement is not None else None
    ),
    "cube_motion_minus_hand_motion_m": (
        (cube_displacement - hand_displacement).tolist()
        if cube_displacement is not None else None
    ),
    "cube_bottom_clearance_m": (
        float(cube_after[2] - 0.025 - 1.035)
        if cube_after is not None else None
    ),
    "actual_tip_gap_m": float(np.linalg.norm(index - thumb)),
    "actual_tip_midpoint": ((thumb + index) / 2).tolist(),
    "hand_pose": pose_after.tolist(),
    "arm_targets": targets,
    "arm_tracking_error_rad": {
        name: float(obs["joint_pos"][name] - targets[name]) for name in arm
    },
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
}
print(json.dumps(state))

if safe and cube_displacement is not None:
    print("lift_assessment", jev.ask(
        {
            "measurements": state,
            "vision_noise_per_sample_m": 0.005,
            "force_or_contact_sensors_available": False,
        },
        {
            "cube_followed_hand": (
                "noul",
                "Do the measured cube and hand displacements support that "
                "the cube was lifted and remains held between the fingers?"
            )
        },
    ))
```

Output:
```
0.0692, -0.1567, 1.0677], [-0.0663, -0.1601, 1.0738], [-0.0661, -0.1521, 1.0725], [-0.0658, -0.1521, 1.0671]], "hand_displacement_m": [-0.001414525979702902, -0.0013555098245721653, 0.012644473546265855], "hand_goal_error_m": [-0.001414525979702902, -0.0013555098245721653, -0.0073555264537341625], "cube_displacement_m": [-0.0007999999999999952, -0.0006000000000000172, 0.0043000000000001926], "cube_motion_minus_hand_motion_m": [0.0006145259797029068, 0.0007555098245721481, -0.008344473546265663], "cube_bottom_clearance_m": 0.007700000000000262, "actual_tip_gap_m": 0.05490874247330748, "actual_tip_midpoint": [-0.06075, -0.1356, 1.0853000000000002], "hand_pose": [[-0.23540682478033884, 0.16514466426756808, 0.9577635615385541, -0.15176904885228953], [0.48260374067516054, 0.8752431551586616, -0.03229775734221362, -0.1866022025901907], [-0.843609751184994, 0.4546172184263799, -0.28573759188170345, 1.1710551380700536], [0.0, 0.0, 0.0, 1.0]], "arm_targets": {"right_shoulder_pitch_joint": -1.4545669892349575, "right_shoulder_roll_joint": -0.5310873048943812, "right_shoulder_yaw_joint": 1.2718972413417848, "right_elbow_joint": 1.0146543100343801, "right_wrist_roll_joint": 0.49588349719562413, "right_wrist_pitch_joint": 0.20522208132807762, "right_wrist_yaw_joint": -0.25627072562536013}, "arm_tracking_error_rad": {"right_shoulder_pitch_joint": 0.0065669892349575765, "right_shoulder_roll_joint": 0.0019873048943811478, "right_shoulder_yaw_joint": 0.001302758658215275, "right_elbow_joint": 0.0005456899656199887, "right_wrist_roll_joint": 0.0018165028043758413, "right_wrist_pitch_joint": 0.004377918671922387, "right_wrist_yaw_joint": 0.004270725625360128}, "right_bodies": {"right_hand_C_MC": [-0.1518, -0.1866, 1.171], "right_wrist_yaw_link": [-0.2075, -0.1846, 1.1878], "right_elbow_link": [-0.4118, -0.2231, 1.3077], "right_thumb_DP": [-0.0827, -0.1193, 1.0878], "right_index_DP": [-0.0388, -0.1519, 1.0828], "right_middle_DP": [-0.0965, -0.1719, 1.117], "right_ring_DP": [-0.106, -0.1896, 1.1082], "right_pinky_DP": [-0.1153, -0.2022, 1.0995]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.448, "right_shoulder_roll_joint": -0.5291, "right_shoulder_yaw_joint": 1.2732, "right_elbow_joint": 1.0152, "right_wrist_roll_joint": 0.4977, "right_wrist_pitch_joint": 0.2096, "right_wrist_yaw_joint": -0.252, "right_thumb_CMC_FE": 1.5645, "right_thumb_CMC_AA": 0.1447, "right_thumb_MCP_FE": -0.5172, "right_thumb_MCP_AA": 0.0523, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.8521, "right_index_MCP_AA": 0.2896, "right_index_PIP": 0.4798, "right_index_DIP": 0.0204, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5708, "right_ring_MCP_AA": 0.3269, "right_ring_PIP": 1.7453, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
lift_assessment {'cube_followed_hand': 0.79}
```

# Latest observation

```json
{"sim_time": 22.9, "perceived_objects": {"orange_cube": {"position": [-0.0769, -0.157, 1.0628], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4915, 0.2309, 1.1065], "right_hand_C_MC": [-0.1518, -0.1866, 1.171], "left_thumb_DP": [-0.3698, 0.2501, 1.098], "left_index_DP": [-0.3591, 0.2536, 1.0628], "left_middle_DP": [-0.3667, 0.242, 1.0451], "left_ring_DP": [-0.3734, 0.2275, 1.0273], "left_pinky_DP": [-0.3762, 0.2088, 1.0315], "right_thumb_DP": [-0.0827, -0.1193, 1.0878], "right_index_DP": [-0.0388, -0.1519, 1.0828], "right_middle_DP": [-0.0965, -0.1719, 1.117], "right_ring_DP": [-0.106, -0.1896, 1.1082], "right_pinky_DP": [-0.1153, -0.2022, 1.0995], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.647, -0.0187, 1.4458], "left_elbow_link": [-0.7651, 0.1781, 1.1502], "right_elbow_link": [-0.4118, -0.2231, 1.3077], "left_wrist_yaw_link": [-0.5296, 0.2204, 1.1486], "right_wrist_yaw_link": [-0.2075, -0.1846, 1.1878]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9293, 0.0215, -0.353, 0.1068], "right_hand_C_MC": [0.2092, 0.774, 0.1364, 0.5818]}, "joint_pos": {"waist_yaw_joint": -0.0, "waist_roll_joint": -0.0005, "waist_pitch_joint": 0.3714, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0331, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.448, "right_shoulder_roll_joint": -0.5291, "right_shoulder_yaw_joint": 1.2732, "right_elbow_joint": 1.0152, "right_wrist_roll_joint": 0.4977, "right_wrist_pitch_joint": 0.2096, "right_wrist_yaw_joint": -0.252, "right_index_MCP_FE": 0.8521, "right_index_MCP_AA": 0.2896, "right_index_PIP": 0.4798, "right_index_DIP": 0.0204, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 1.5708, "right_ring_MCP_AA": 0.3269, "right_ring_PIP": 1.7453, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.5645, "right_thumb_CMC_AA": 0.1447, "right_thumb_MCP_FE": -0.5172, "right_thumb_MCP_AA": 0.0523, "right_thumb_IP": 0.03}}
```
