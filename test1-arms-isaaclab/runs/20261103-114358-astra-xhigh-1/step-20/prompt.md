# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 20 of at most 20.

(Turns 1-13 are omitted; their effects are in the observation.)

# Your earlier turns

## Turn 14

```python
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
```

Output:
```
0.061313091705688494, -0.1475320585066151, 1.0834499203206096], 'reference_goal': [-0.0717, -0.161, 1.0609999999999997], 'position_error_m': 0.0001129101013973752, 'orientation_error_rad': 0.0, 'minimum_checked_link_z_m': 1.0693409004205228, 'open_fingertips_clear_cube': True, 'largest_joint_change_rad': 0.07556682088363473, 'safe_to_move': True}
{"moved": true, "sim_time": 28.1, "cube_after_median": [-0.0794, -0.1641, 1.0562], "cube_samples_after": [[-0.0617, -0.1641, 1.0486], [-0.0802, -0.1604, 1.0562], [-0.0702, -0.1587, 1.0579], [-0.0794, -0.1688, 1.0552], [-0.0844, -0.1577, 1.0667], [-0.0833, -0.1697, 1.0499], [-0.0818, -0.1793, 1.053], [-0.0705, -0.1655, 1.063], [-0.0794, -0.1549, 1.0597]], "cube_displacement_m": [-0.0076999999999999985, -0.0030999999999999917, -0.00649999999999995], "actual_closed_reference_center": [-0.07099909274662382, -0.1591975360512484, 1.0675626103996725], "reference_goal_error_m": [0.0007009072533761818, 0.0018024639487516092, 0.006562610399672764], "correction_needed_before_closing": true, "actual_open_tip_gap_m": 0.08453218322035697, "right_fingertips": {"right_thumb_DP": [-0.0883, -0.1211, 1.0808], "right_index_DP": [-0.0225, -0.174, 1.0766], "right_middle_DP": [-0.1065, -0.1834, 1.1013], "right_ring_DP": [-0.1158, -0.2006, 1.0922], "right_pinky_DP": [-0.125, -0.2143, 1.0832]}, "hand_pose": [[-0.22194181256259204, 0.15534625069525496, 0.962605602607793, -0.16270466458897337], [0.4818207303660891, 0.8757479611604717, -0.03023885309618722, -0.19882507800017016], [-0.8476973348869745, 0.45709212089977047, -0.2692140820356861, 1.1541529026652695], [0.0, 0.0, 0.0, 1.0]], "arm_targets": {"right_shoulder_pitch_joint": -1.3921097120538746, "right_shoulder_roll_joint": -0.5321901560767065, "right_shoulder_yaw_joint": 1.276030447450814, "right_elbow_joint": 1.0543031422791709, "right_wrist_roll_joint": 0.48945320476737036, "right_wrist_pitch_joint": 0.13423317911636526, "right_wrist_yaw_joint": -0.27235435755199244}, "arm_actual_minus_target_rad": {"right_shoulder_pitch_joint": 0.0006097120538746115, "right_shoulder_roll_joint": 0.0006901560767065273, "right_shoulder_yaw_joint": -0.0003304474508138977, "right_elbow_joint": -0.0003031422791708316, "right_wrist_roll_joint": -0.0007532047673703413, "right_wrist_pitch_joint": -0.006633179116365268, "right_wrist_yaw_joint": -0.007345642448007561}, "right_finger_joints": {"right_thumb_CMC_FE": 1.3824, "right_thumb_CMC_AA": 0.1496, "right_thumb_MCP_FE": -0.4917, "right_thumb_MCP_AA": 0.067, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5514, "right_index_MCP_AA": 0.2907, "right_index_PIP": 0.2502, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5709, "right_middle_MCP_AA": 0.2928, "right_middle_PIP": 1.7453, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 15

```python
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
```

Output:
```
tion_check {'cube_median': [-0.077, -0.1671, 1.0568], 'reference_before': [-0.07099909274662382, -0.1591975360512484, 1.0675626103996725], 'goal': [-0.077, -0.1671, 1.0614999999999999], 'position_error_m': 2.1599660074216163e-06, 'rotation_error_rad': 0.0, 'minimum_checked_z_m': 1.0705764764135728, 'open_fingers_clear_cube': True, 'safe_to_move': True}
{"moved": true, "sim_time": 30.1, "cube_after_median": [-0.0808, -0.1676, 1.0577], "cube_samples_after": [[-0.0812, -0.169, 1.0431], [-0.0795, -0.1717, 1.0528], [-0.0833, -0.1626, 1.0519], [-0.0873, -0.1631, 1.0616], [-0.0849, -0.1635, 1.0563], [-0.0786, -0.1726, 1.062], [-0.0741, -0.1631, 1.0606], [-0.0989, -0.165, 1.0577], [-0.0808, -0.1695, 1.0581], [-0.078, -0.1676, 1.0555], [-0.0739, -0.1718, 1.0629]], "actual_closed_reference_center": [-0.07555762489919637, -0.1642163510628885, 1.065425607659066], "actual_minus_goal_m": [0.001442375100803625, 0.002883648937111488, 0.003925607659066133], "cube_displacement_m": [-0.003799999999999998, -0.0005000000000000004, 0.0009000000000001229], "actual_tip_gap_m": 0.08650393054653643, "right_fingertips": {"right_thumb_DP": [-0.0944, -0.1246, 1.0791], "right_index_DP": [-0.0271, -0.1788, 1.0751], "right_middle_DP": [-0.1114, -0.1886, 1.0985], "right_ring_DP": [-0.1204, -0.206, 1.0892], "right_pinky_DP": [-0.1294, -0.2198, 1.08]}, "hand_pose": [[-0.21197562026479053, 0.1435837955223522, 0.9666696445591628, -0.16832059317375328], [0.4841940421348659, 0.8746386319579194, -0.02373788843182168, -0.2047223520046832], [-0.8488949416233987, 0.46302387974719716, -0.2549244345471023, 1.1504692923573512], [0.0, 0.0, 0.0, 1.0]], "arm_targets": {"right_shoulder_pitch_joint": -1.3656947640398245, "right_shoulder_roll_joint": -0.5632376543755857, "right_shoulder_yaw_joint": 1.2750380562954802, "right_elbow_joint": 1.015018228535425, "right_wrist_roll_joint": 0.4886398346199033, "right_wrist_pitch_joint": 0.12146164034856423, "right_wrist_yaw_joint": -0.2943733800794013}, "arm_tracking_error_rad": {"right_shoulder_pitch_joint": -0.0005052359601755985, "right_shoulder_roll_joint": 0.0010376543755856726, "right_shoulder_yaw_joint": -0.0007380562954801828, "right_elbow_joint": -0.0006182285354250361, "right_wrist_roll_joint": -0.0008398346199032791, "right_wrist_pitch_joint": -0.010361640348564224, "right_wrist_yaw_joint": -0.008826619920598744}, "right_finger_joints": {"right_thumb_CMC_FE": 1.3666, "right_thumb_CMC_AA": 0.1344, "right_thumb_MCP_FE": -0.4972, "right_thumb_MCP_AA": 0.0697, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5515, "right_index_MCP_AA": 0.2907, "right_index_PIP": 0.2502, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5709, "right_middle_MCP_AA": 0.2867, "right_middle_PIP": 1.7454, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 16

```python
import json

def measure_cube(first):
    readings = [first] + [robot.observe() for _ in range(8)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    center = (
        np.median(np.asarray(points, dtype=float), axis=0)
        if points else None
    )
    return readings[-1], center

obs, cube_before = measure_cube(robot.observe())
q0 = dict(obs["joint_pos"])
link = "right_hand_C_MC"
tips = ["right_thumb_DP", "right_index_DP"]
base_before = kin.position(q0, link)

targets = {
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
targets = {
    name: float(np.clip(value, *kin.limits[name]))
    for name, value in targets.items()
}
q_closed = dict(q0)
q_closed.update(targets)
predicted_tips = {
    name: kin.position(q_closed, name) for name in tips
}
closed_midpoint = (
    predicted_tips[tips[0]] + predicted_tips[tips[1]]
) / 2

minimum_z = float("inf")
minimum_gap = float("inf")
maximum_motion = 0.0
for fraction in np.linspace(0.0, 1.0, 41):
    sample = dict(q0)
    for name, target in targets.items():
        sample[name] += fraction * (target - q0[name])
    positions = [kin.position(sample, name) for name in tips]
    minimum_gap = min(
        minimum_gap, float(np.linalg.norm(positions[1] - positions[0]))
    )
    for name, point in zip(tips, positions):
        minimum_z = min(minimum_z, float(point[2]))
        maximum_motion = max(
            maximum_motion,
            float(np.linalg.norm(point - kin.position(q0, name))),
        )

alignment_error = (
    closed_midpoint - cube_before if cube_before is not None else None
)
safe = bool(
    alignment_error is not None
    and np.linalg.norm(alignment_error[:2]) <= 0.018
    and abs(alignment_error[2]) <= 0.018
    and minimum_z >= 1.053
    and minimum_gap >= 0.020
    and maximum_motion <= 0.055
)
print("closure_geometry", {
    "closed_midpoint_m": closed_midpoint.tolist(),
    "midpoint_minus_cube_m": (
        alignment_error.tolist() if alignment_error is not None else None
    ),
    "minimum_tip_z_m": minimum_z,
    "minimum_geometric_gap_m": minimum_gap,
    "maximum_tip_motion_m": maximum_motion,
    "safe_to_move": safe,
})

if safe:
    # Existing arm targets remain active throughout the finger closure.
    obs = robot.move_joints(targets, duration=1.8)
else:
    print("No motion: closure geometry or alignment checks failed.")

obs, cube_after = measure_cube(obs)
actual_tips = {
    name: np.asarray(obs["bodies"][name], dtype=float) for name in tips
}
actual_midpoint = (actual_tips[tips[0]] + actual_tips[tips[1]]) / 2

state = {
    "moved": safe,
    "sim_time": float(obs["sim_time"]),
    "cube_before_median": (
        cube_before.tolist() if cube_before is not None else None
    ),
    "cube_after_median": (
        cube_after.tolist() if cube_after is not None else None
    ),
    "cube_displacement_m": (
        (cube_after - cube_before).tolist()
        if cube_after is not None and cube_before is not None else None
    ),
    "actual_fingertips": {
        name: point.tolist() for name, point in actual_tips.items()
    },
    "actual_tip_gap_m": float(np.linalg.norm(
        actual_tips[tips[1]] - actual_tips[tips[0]]
    )),
    "actual_tip_midpoint": actual_midpoint.tolist(),
    "midpoint_minus_cube_m": (
        (actual_midpoint - cube_after).tolist()
        if cube_after is not None else None
    ),
    "hand_base_displacement_m": (
        kin.position(obs["joint_pos"], link) - base_before
    ).tolist(),
    "hand_pose": kin.fk(obs["joint_pos"], link).tolist(),
    "finger_targets": targets,
    "finger_actual_minus_target_rad": {
        name: float(obs["joint_pos"][name] - target)
        for name, target in targets.items()
    },
    "actual_minus_predicted_tip_m": {
        name: (actual_tips[name] - predicted_tips[name]).tolist()
        for name in tips
    },
}
print(json.dumps(state))

if safe and cube_after is not None:
    print("grip_assessment", jev.ask(
        {
            "measurements": state,
            "cube_size_m": 0.05,
            "table_z_m": 1.035,
            "vision_noise_m": 0.005,
            "force_or_contact_sensors_available": False,
        },
        {
            "verification_lift_supported": (
                "noul",
                "Do the measured fingertip positions and joint tracking "
                "residuals suggest opposing contact sufficient for a slow "
                "3 cm verification lift, without assuming grasp success?"
            )
        },
    ))
```

Output:
```
closure_geometry {'closed_midpoint_m': [-0.07555763315094138, -0.16421634042032765, 1.0654256179485946], 'midpoint_minus_cube_m': [0.005642366849058611, 0.002683659579672343, 0.006125617948594675], 'minimum_tip_z_m': 1.0653465921915235, 'minimum_geometric_gap_m': 0.02774917090884348, 'maximum_tip_motion_m': 0.03993850685528256, 'safe_to_move': True}
{"moved": true, "sim_time": 31.9, "cube_before_median": [-0.0812, -0.1669, 1.0593], "cube_after_median": [-0.0808, -0.1697, 1.0559], "cube_displacement_m": [0.0003999999999999976, -0.002799999999999997, -0.0033999999999998476], "actual_fingertips": {"right_thumb_DP": [-0.0944, -0.1407, 1.0706], "right_index_DP": [-0.0514, -0.1672, 1.0686]}, "actual_tip_gap_m": 0.050549480709498884, "actual_tip_midpoint": [-0.07289999999999999, -0.15394999999999998, 1.0695999999999999], "midpoint_minus_cube_m": [0.007900000000000004, 0.015750000000000014, 0.013699999999999823], "hand_base_displacement_m": [0.00044233060937601265, 0.0013833187144272618, 0.0015988932644666054], "hand_pose": [[-0.2092367831098994, 0.13823967987230057, 0.9680443849896201, -0.16787826256437727], [0.4864083598295302, 0.8735116500429283, -0.01960606869640089, -0.20333903329025593], [-0.8483083354648486, 0.46676262084173203, -0.2500116540280011, 1.1520681856218178], [0.0, 0.0, 0.0, 1.0]], "finger_targets": {"right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03}, "finger_actual_minus_target_rad": {"right_thumb_CMC_FE": -0.22240000000000015, "right_thumb_CMC_AA": -0.08970000000000003, "right_thumb_MCP_FE": -0.03370000000000006, "right_thumb_MCP_AA": 0.0648, "right_thumb_IP": 0.0, "right_index_MCP_FE": -0.1169, "right_index_MCP_AA": 0.0027000000000000357, "right_index_PIP": -0.05480000000000007, "right_index_DIP": -0.009599999999999997}, "actual_minus_predicted_tip_m": {"right_thumb_DP": [-0.005180203359885269, 0.021099076418016505, 0.00509535629433433], "right_index_DP": [0.01049546966176803, -0.000566395577361184, 0.003253407808476494]}}
grip_assessment {'verification_lift_supported': 0.38}
```

## Turn 17

```python
import json

def measure(first):
    readings = [first] + [robot.observe() for _ in range(8)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    center = np.median(np.asarray(points, dtype=float), axis=0) if points else None
    return readings[-1], center

obs, cube_before = measure(robot.observe())
q0 = dict(obs["joint_pos"])
arm = list(ARM_JOINTS["right"])
link = "right_hand_C_MC"
pose0 = kin.fk(q0, link)
base0 = pose0[:3, 3].copy()
rotation0 = pose0[:3, :3].copy()
goal = base0 + np.array([0.0, 0.0, 0.030])

def features(q):
    pose = kin.fk(q, link)
    return np.r_[pose[:3, 3], 0.10 * pose[:3, 0], 0.10 * pose[:3, 1]]

desired = np.r_[goal, 0.10 * rotation0[:, 0], 0.10 * rotation0[:, 1]]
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
    if error_norm < 0.0002:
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
position_error = float(np.linalg.norm(predicted_pose[:3, 3] - goal))
rotation_error = float(np.arccos(np.clip(
    (np.trace(rotation0.T @ predicted_pose[:3, :3]) - 1.0) / 2.0,
    -1.0, 1.0,
)))

tips = [
    f"right_{finger}_DP"
    for finger in ["thumb", "index", "middle", "ring", "pinky"]
]
checked_links = [link, "right_wrist_yaw_link", "right_elbow_link"] + tips
minimum_z = float("inf")
maximum_lateral_motion = 0.0
maximum_downward_motion = 0.0

for fraction in np.linspace(0.0, 1.0, 41):
    sample = dict(q0)
    for name, target in targets.items():
        sample[name] += fraction * (target - q0[name])
    for body in checked_links:
        point = kin.position(sample, body)
        if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
            minimum_z = min(minimum_z, float(point[2]))
        if body in tips:
            displacement = point - kin.position(q0, body)
            maximum_lateral_motion = max(
                maximum_lateral_motion,
                float(np.linalg.norm(displacement[:2])),
            )
            maximum_downward_motion = max(
                maximum_downward_motion, float(-displacement[2])
            )

safe = bool(
    cube_before is not None
    and position_error <= 0.002
    and rotation_error <= 0.025
    and minimum_z >= 1.055
    and maximum_lateral_motion <= 0.008
    and maximum_downward_motion <= 0.002
    and max(abs(targets[n] - q0[n]) for n in arm) <= 0.35
)
print("verification_lift_geometry", {
    "safe_to_move": safe,
    "position_error_m": position_error,
    "orientation_error_rad": rotation_error,
    "minimum_checked_z_m": minimum_z,
    "maximum_tip_lateral_motion_m": maximum_lateral_motion,
    "maximum_tip_downward_motion_m": maximum_downward_motion,
})

start_time = float(obs["sim_time"])
if safe:
    # Omitted finger joints retain their commanded pinch targets.
    obs = robot.move_joints(targets, duration=2.5)
else:
    print("No motion: verification lift failed geometric checks.")

obs, cube_after = measure(obs)
pose_after = kin.fk(obs["joint_pos"], link)
hand_motion = pose_after[:3, 3] - base0
cube_motion = (
    cube_after - cube_before
    if cube_after is not None and cube_before is not None else None
)
thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)

state = {
    "moved": safe,
    "sim_time": float(obs["sim_time"]),
    "elapsed_s": float(obs["sim_time"]) - start_time,
    "cube_before_median": cube_before.tolist() if cube_before is not None else None,
    "cube_after_median": cube_after.tolist() if cube_after is not None else None,
    "hand_displacement_m": hand_motion.tolist(),
    "hand_goal_error_m": (pose_after[:3, 3] - goal).tolist(),
    "cube_displacement_m": cube_motion.tolist() if cube_motion is not None else None,
    "cube_motion_minus_hand_motion_m": (
        (cube_motion - hand_motion).tolist() if cube_motion is not None else None
    ),
    "estimated_cube_bottom_clearance_m": (
        float(cube_after[2] - 0.025 - 1.035)
        if cube_after is not None else None
    ),
    "actual_thumb_position": thumb.tolist(),
    "actual_index_position": index.tolist(),
    "actual_tip_gap_m": float(np.linalg.norm(index - thumb)),
    "actual_tip_midpoint": ((thumb + index) / 2).tolist(),
    "hand_pose": pose_after.tolist(),
    "arm_targets": targets,
    "arm_tracking_error_rad": {
        name: float(obs["joint_pos"][name] - targets[name]) for name in arm
    },
    "right_finger_joints": {
        name: float(obs["joint_pos"][name])
        for names in HAND_JOINTS["right"].values() for name in names
    },
}
print(json.dumps(state))

if safe and cube_motion is not None:
    print("verification_assessment", jev.ask(
        {
            "measurements": state,
            "vision_noise_per_sample_m": 0.005,
            "median_sample_count": 9,
            "force_or_contact_sensors_available": False,
        },
        {
            "cube_followed_hand": (
                "noul",
                "Do the measured vertical rise and relative displacement "
                "support that the cube followed the hand and remains held?"
            )
        },
    ))
```

Output:
```
verification_lift_geometry {'safe_to_move': True, 'position_error_m': 1.4818741316513707e-06, 'orientation_error_rad': 0.0, 'minimum_checked_z_m': 1.0686141135560496, 'maximum_tip_lateral_motion_m': 0.0010191681682625395, 'maximum_tip_downward_motion_m': 0.0}
{"moved": true, "sim_time": 34.4, "elapsed_s": 2.5, "cube_before_median": [-0.0848, -0.1718, 1.0585], "cube_after_median": [-0.0878, -0.1769, 1.0666], "hand_displacement_m": [-0.0008005659992794956, -0.0010886562980090275, 0.019822921969558482], "hand_goal_error_m": [-0.0008005659992794956, -0.0010886562980090275, -0.010177078030441544], "cube_displacement_m": [-0.0030000000000000027, -0.005099999999999993, 0.008099999999999996], "cube_motion_minus_hand_motion_m": [-0.002199434000720507, -0.004011343701990966, -0.011722921969558486], "estimated_cube_bottom_clearance_m": 0.006600000000000161, "actual_thumb_position": [-0.0998, -0.1462, 1.0854], "actual_index_position": [-0.0568, -0.1676, 1.0855], "actual_tip_gap_m": 0.04803092753632809, "actual_tip_midpoint": [-0.07830000000000001, -0.15689999999999998, 1.0854499999999998], "hand_pose": [[-0.22740583969573808, 0.14973647249513386, 0.9622191779526114, -0.16867882856365676], [0.48961793593621883, 0.8717091511364163, -0.019938044280966422, -0.20442768958826496], [-0.8417606648129159, 0.46658579136413353, -0.27154536333117346, 1.1718911075913763], [0.0, 0.0, 0.0, 1.0]], "arm_targets": {"right_shoulder_pitch_joint": -1.3996562055859678, "right_shoulder_roll_joint": -0.6815910675432373, "right_shoulder_yaw_joint": 1.2621244327345735, "right_elbow_joint": 0.7712654776313584, "right_wrist_roll_joint": 0.5134527894604106, "right_wrist_pitch_joint": 0.2586099936721005, "right_wrist_yaw_joint": -0.3140009120439371}, "arm_tracking_error_rad": {"right_shoulder_pitch_joint": 0.0058562055859678885, "right_shoulder_roll_joint": 0.0023910675432372575, "right_shoulder_yaw_joint": 0.001675567265426503, "right_elbow_joint": 0.000134522368641532, "right_wrist_roll_joint": 0.002847210539589362, "right_wrist_pitch_joint": 0.0025900063278994634, "right_wrist_yaw_joint": 0.004400912043937111}, "right_finger_joints": {"right_thumb_CMC_FE": 1.7188, "right_thumb_CMC_AA": 0.1599, "right_thumb_MCP_FE": -0.5237, "right_thumb_MCP_AA": 0.0484, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.8703, "right_index_MCP_AA": 0.2956, "right_index_PIP": 0.5003, "right_index_DIP": 0.0146, "right_middle_MCP_FE": 1.5708, "right_middle_MCP_AA": 0.3049, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5709, "right_ring_MCP_AA": 0.3492, "right_ring_PIP": 1.7453, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
verification_assessment {'cube_followed_hand': 0.75}
```

## Turn 18

```python
import json

TABLE_Z = 1.035
LINK = "right_hand_C_MC"
ARM = list(ARM_JOINTS["right"])
TIPS = [f"right_{f}_DP" for f in ["thumb", "index", "middle", "ring", "pinky"]]

def measure(first):
    readings = [first] + [robot.observe() for _ in range(10)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    center = np.median(np.asarray(points, dtype=float), axis=0) if points else None
    return readings[-1], center

def solve_pose(q0, goal, rotation):
    def features(q):
        pose = kin.fk(q, LINK)
        return np.r_[pose[:3, 3], 0.10 * pose[:3, 0], 0.10 * pose[:3, 1]]

    desired = np.r_[goal, 0.10 * rotation[:, 0], 0.10 * rotation[:, 1]]
    q = dict(q0)
    best_q, best_error = dict(q0), float("inf")
    for _ in range(140):
        current = features(q)
        error = desired - current
        norm = float(np.linalg.norm(error))
        if norm < best_error:
            best_q, best_error = dict(q), norm
        if norm < 0.0002:
            break
        jacobian = np.empty((9, len(ARM)))
        for column, name in enumerate(ARM):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (features(perturbed) - current) / 1e-4
        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.006**2 * np.eye(len(ARM)),
            jacobian.T @ error,
        )
        step *= min(1.0, 0.04 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(ARM, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))
    return best_q

obs, cube = measure(robot.observe())
last_targets = None
reason = "increment limit reached"
ready = False

if cube is None:
    reason = "cube is not visible; no motion"
else:
    size = float(obs["perceived_objects"]["orange_cube"]["size_m"])
    # This bounds the cube's half-height even if it rotates.
    half_height_bound = np.sqrt(3.0) * size / 2.0
    target_cube_z = TABLE_Z + 0.100 + half_height_bound + 0.012
    initial_cube = cube.copy()
    initial_pose = kin.fk(obs["joint_pos"], LINK)
    reference_rotation = initial_pose[:3, :3].copy()
    initial_relative = reference_rotation.T @ (cube - initial_pose[:3, 3])

    print("lift_start", {
        "sim_time": float(obs["sim_time"]),
        "cube_median": cube.tolist(),
        "target_cube_center_z_m": float(target_cube_z),
        "hand_pose": initial_pose.tolist(),
    })

    for increment in range(8):
        if cube[2] >= target_cube_z:
            ready = True
            reason = "height reached; two-second hold remains"
            break

        q0 = dict(obs["joint_pos"])
        pose0 = kin.fk(q0, LINK)
        cube_before = cube.copy()
        dz = min(
            0.020 if increment == 0 else 0.025,
            max(0.006, target_cube_z - cube[2] + 0.003),
        )
        selected = None

        # Small backward corrections are allowed if a vertical target
        # cannot be reached with adequate geometric clearance.
        for dx in [0.0, -0.005, -0.010]:
            goal = pose0[:3, 3] + np.array([dx, 0.0, dz])
            predicted = solve_pose(q0, goal, reference_rotation)
            pose_predicted = kin.fk(predicted, LINK)
            position_error = float(np.linalg.norm(pose_predicted[:3, 3] - goal))
            rotation_error = float(np.arccos(np.clip(
                (np.trace(reference_rotation.T @ pose_predicted[:3, :3]) - 1) / 2,
                -1, 1,
            )))
            targets = {name: float(predicted[name]) for name in ARM}
            minimum_z = float("inf")
            downward = 0.0
            lateral = 0.0

            for fraction in np.linspace(0.0, 1.0, 31):
                sample = dict(q0)
                for name, target in targets.items():
                    sample[name] += fraction * (target - q0[name])
                for body in [LINK, "right_wrist_yaw_link", "right_elbow_link"] + TIPS:
                    point = kin.position(sample, body)
                    if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                        minimum_z = min(minimum_z, float(point[2]))
                    if body in TIPS:
                        displacement = point - kin.position(q0, body)
                        downward = max(downward, float(-displacement[2]))
                        lateral = max(lateral, float(np.linalg.norm(displacement[:2])))

            safe = (
                position_error <= 0.002
                and rotation_error <= 0.025
                and minimum_z >= TABLE_Z + 0.020
                and downward <= 0.002
                and lateral <= 0.014
                and max(abs(targets[n] - q0[n]) for n in ARM) <= 0.35
            )
            if safe:
                selected = (targets, goal)
                break

        if selected is None:
            reason = "no increment passed pose and clearance checks"
            break

        targets, goal = selected
        # Finger joints retain their existing pinch targets.
        obs = robot.move_joints(targets, duration=1.8)
        last_targets = targets
        obs, cube = measure(obs)
        pose_after = kin.fk(obs["joint_pos"], LINK)
        hand_motion = pose_after[:3, 3] - pose0[:3, 3]

        if cube is None:
            reason = "cube became invisible; stopped lifting with pinch maintained"
            print("lift_stopped", {
                "reason": reason,
                "hand_goal_error_m": (pose_after[:3, 3] - goal).tolist(),
            })
            break

        cube_motion = cube - cube_before
        relative = pose_after[:3, :3].T @ (cube - pose_after[:3, 3])
        relative_drift = float(np.linalg.norm(relative - initial_relative))
        thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
        index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)
        midpoint = (thumb + index) / 2
        tip_gap = float(np.linalg.norm(index - thumb))

        follows = bool(
            hand_motion[2] >= 0.004
            and cube_motion[2] >= max(0.004, 0.35 * hand_motion[2])
            and np.linalg.norm(cube_motion - hand_motion) <= 0.018
            and relative_drift <= 0.025
            and np.linalg.norm(cube - midpoint) <= 0.055
            and 0.025 <= tip_gap <= 0.075
        )
        print(json.dumps({
            "increment": increment + 1,
            "sim_time": float(obs["sim_time"]),
            "cube_median": cube.tolist(),
            "hand_displacement_m": hand_motion.tolist(),
            "cube_displacement_m": cube_motion.tolist(),
            "hand_goal_error_m": (pose_after[:3, 3] - goal).tolist(),
            "relative_drift_since_start_m": relative_drift,
            "actual_tip_gap_m": tip_gap,
            "conservative_bottom_clearance_m": float(
                cube[2] - half_height_bound - TABLE_Z
            ),
            "cube_following_hand": follows,
        }))

        if not follows:
            reason = "cube following or grip check failed; stopped lifting"
            break

        if cube[2] >= target_cube_z:
            ready = True
            reason = "height reached; two-second hold remains"
            break

    print("height_ready_for_hold", ready)

print(json.dumps({
    "status": reason,
    "sim_time": float(obs["sim_time"]),
    "cube_median": cube.tolist() if cube is not None else None,
    "hand_pose": kin.fk(obs["joint_pos"], LINK).tolist(),
    "last_arm_targets": last_targets,
    "right_finger_joints": {
        name: float(obs["joint_pos"][name])
        for names in HAND_JOINTS["right"].values() for name in names
    },
}))
```

Output:
```
median": [-0.1021, -0.1875, 1.1359], "hand_displacement_m": [-0.001363873583337949, -0.00032251585524187276, 0.020550565114875186], "cube_displacement_m": [-0.006099999999999994, -0.0010000000000000009, 0.023699999999999832], "hand_goal_error_m": [-0.001363873583337949, -0.00032251585524187276, -0.004449434885124726], "relative_drift_since_start_m": 0.016112404595541138, "actual_tip_gap_m": 0.038097112751493384, "conservative_bottom_clearance_m": 0.05759872981077807, "cube_following_hand": true}
{"increment": 5, "sim_time": 43.4, "cube_median": [-0.1062, -0.1885, 1.1573], "hand_displacement_m": [-0.0011303229517967694, 0.0002620632846728199, 0.020819698006034226], "cube_displacement_m": [-0.004100000000000006, -0.0010000000000000009, 0.021400000000000086], "hand_goal_error_m": [-0.0011303229517967694, 0.0002620632846728199, -0.004180301993965685], "relative_drift_since_start_m": 0.01916984856273311, "actual_tip_gap_m": 0.03711401352589073, "conservative_bottom_clearance_m": 0.07899872981077816, "cube_following_hand": true}
{"increment": 6, "sim_time": 45.2, "cube_median": [-0.052, -0.2291, 1.0621], "hand_displacement_m": [-0.001030755582035553, 0.0001781379596603183, 0.02105653300966215], "cube_displacement_m": [0.054200000000000005, -0.0406, -0.09519999999999995], "hand_goal_error_m": [-0.001030755582035553, 0.0001781379596603183, -0.003943466990337763], "relative_drift_since_start_m": 0.14089631019862078, "actual_tip_gap_m": 0.02812418887719253, "conservative_bottom_clearance_m": -0.016201270189221795, "cube_following_hand": false}
height_ready_for_hold False
{"status": "cube following or grip check failed; stopped lifting", "sim_time": 45.2, "cube_median": [-0.052, -0.2291, 1.0621], "hand_pose": [[-0.23942024108294768, 0.1539686026222258, 0.9586301646307032, -0.1772537513048987], [0.4910885684755681, 0.8709392092815947, -0.017233801265336225, -0.20568297086412254], [-0.8375620108672324, 0.4666462463495226, -0.28413264487333356, 1.2911071114053032], [0.0, 0.0, 0.0, 1.0]], "last_arm_targets": {"right_shoulder_pitch_joint": -1.6744843354525445, "right_shoulder_roll_joint": -0.9899068891604876, "right_shoulder_yaw_joint": 1.373138106430009, "right_elbow_joint": 0.2748692371290824, "right_wrist_roll_joint": 0.7615306799096356, "right_wrist_pitch_joint": 0.575999915599823, "right_wrist_yaw_joint": -0.3072620672289027}, "right_finger_joints": {"right_thumb_CMC_FE": 1.8712, "right_thumb_CMC_AA": 0.2659, "right_thumb_MCP_FE": -0.4901, "right_thumb_MCP_AA": -0.0005, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.9505, "right_index_MCP_AA": 0.2905, "right_index_PIP": 0.5499, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3058, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 19

```python
import json

TABLE_Z = 1.035
LINK = "right_hand_C_MC"
ARM = list(ARM_JOINTS["right"])
TIPS = [f"right_{f}_DP" for f in ("thumb", "index", "middle", "ring", "pinky")]

def measure(first):
    observations = [first] + [robot.observe() for _ in range(14)]
    points = [
        o["perceived_objects"]["orange_cube"]["position"]
        for o in observations
        if "orange_cube" in o["perceived_objects"]
    ]
    center = np.median(np.asarray(points, dtype=float), axis=0) if points else None
    return observations[-1], center

def solve_thumb_pose(q0, goal, rotation):
    def features(q):
        pose = kin.fk(q, LINK)
        return np.r_[
            kin.position(q, "right_thumb_DP"),
            0.10 * pose[:3, 0],
            0.10 * pose[:3, 1],
        ]

    desired = np.r_[goal, 0.10 * rotation[:, 0], 0.10 * rotation[:, 1]]
    q = dict(q0)
    best, best_error = dict(q), float("inf")
    for _ in range(160):
        current = features(q)
        error = desired - current
        norm = float(np.linalg.norm(error))
        if norm < best_error:
            best, best_error = dict(q), norm
        if norm < 0.0002:
            break
        jacobian = np.empty((9, len(ARM)))
        for column, name in enumerate(ARM):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (features(perturbed) - current) / 1e-4
        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.006**2 * np.eye(len(ARM)),
            jacobian.T @ error,
        )
        step *= min(1.0, 0.04 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(ARM, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))
    return best

def recover():
    obs, cube = measure(robot.observe())
    if cube is None:
        print("RECOVERY_STOPPED: cube is not visible.")
        return

    size = float(obs["perceived_objects"]["orange_cube"]["size_m"])
    if abs(cube[2] - (TABLE_Z + size / 2)) > 0.015:
        print("RECOVERY_STOPPED: cube resting height is uncertain.", cube.tolist())
        return

    original_cube = cube.copy()
    q0 = dict(obs["joint_pos"])
    opening = {
        "right_index_MCP_FE": 0.35,
        "right_index_MCP_AA": 0.29,
        "right_index_PIP": 0.15,
        "right_index_DIP": 0.03,
    }
    opening = {
        name: float(np.clip(value, *kin.limits[name]))
        for name, value in opening.items()
    }

    minimum_z = float("inf")
    for fraction in np.linspace(0, 1, 31):
        sample = dict(q0)
        for name, target in opening.items():
            sample[name] += fraction * (target - q0[name])
        minimum_z = min(
            minimum_z,
            *(float(kin.position(sample, tip)[2]) for tip in TIPS),
        )
    if minimum_z < TABLE_Z + size + 0.035:
        print("RECOVERY_STOPPED: insufficient clearance for opening.", minimum_z)
        return

    # Capture the measured arm pose while opening; retain thumb pinch targets.
    opening_command = {name: float(q0[name]) for name in ARM}
    opening_command.update(opening)
    obs = robot.move_joints(opening_command, duration=1.2)
    obs, cube = measure(obs)
    print("index_opened", {
        "sim_time": float(obs["sim_time"]),
        "thumb": obs["bodies"]["right_thumb_DP"],
        "index": obs["bodies"]["right_index_DP"],
        "opening_tracking_error_rad": {
            name: float(obs["joint_pos"][name] - target)
            for name, target in opening.items()
        },
    })
    if cube is None or np.linalg.norm(cube - original_cube) > 0.015:
        print("RECOVERY_STOPPED: cube position changed or became unavailable.")
        return

    rotation = kin.fk(obs["joint_pos"], LINK)[:3, :3].copy()
    # Place the thumb outside the negative-x face. The index remains open
    # on the opposite side until the next turn.
    goal_final = np.array([
        cube[0] - size / 2 - 0.011,
        cube[1],
        TABLE_Z + size / 2 + 0.003,
    ])
    high_z = max(
        float(obs["bodies"]["right_thumb_DP"][2]),
        TABLE_Z + size + 0.045,
    )
    aligned_above = False
    ready = False
    last_targets = opening_command
    reason = "approach increment limit reached"

    for increment in range(9):
        q0 = dict(obs["joint_pos"])
        thumb0 = kin.position(q0, "right_thumb_DP")
        if aligned_above and np.linalg.norm(thumb0 - goal_final) <= 0.004:
            ready = True
            reason = "open hand positioned beside cube; closure remains"
            break

        goal = goal_final.copy()
        if not aligned_above:
            goal[2] = high_z
        else:
            goal[2] = max(goal_final[2], thumb0[2] - 0.035)

        predicted = solve_thumb_pose(q0, goal, rotation)
        targets = {name: float(predicted[name]) for name in ARM}
        pose_predicted = kin.fk(predicted, LINK)
        position_error = float(np.linalg.norm(
            kin.position(predicted, "right_thumb_DP") - goal
        ))
        rotation_error = float(np.arccos(np.clip(
            (np.trace(rotation.T @ pose_predicted[:3, :3]) - 1) / 2,
            -1, 1,
        )))

        minimum_z = float("inf")
        cube_clear = True
        for fraction in np.linspace(0, 1, 51):
            sample = dict(q0)
            for name, target in targets.items():
                sample[name] += fraction * (target - q0[name])
            for body in [LINK, "right_wrist_yaw_link", "right_elbow_link"] + TIPS:
                point = kin.position(sample, body)
                if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                    minimum_z = min(minimum_z, float(point[2]))
                if body in TIPS and point[2] < TABLE_Z + size + 0.015:
                    cube_clear = cube_clear and bool(np.any(
                        np.abs(point[:2] - cube[:2]) > size / 2 + 0.008
                    ))

        safe = bool(
            position_error <= 0.002
            and rotation_error <= 0.025
            and minimum_z >= TABLE_Z + 0.023
            and cube_clear
            and max(abs(targets[n] - q0[n]) for n in ARM) <= 0.55
        )
        print("approach_geometry", {
            "increment": increment + 1,
            "safe": safe,
            "position_error_m": position_error,
            "rotation_error_rad": rotation_error,
            "minimum_checked_z_m": minimum_z,
            "fingertips_clear_cube": cube_clear,
        })
        if not safe:
            reason = "approach stopped at geometric clearance check"
            break

        obs = robot.move_joints(targets, duration=2.0)
        last_targets = targets
        obs, cube_after = measure(obs)
        actual_thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
        actual_error = actual_thumb - goal
        print("approach_observed", {
            "sim_time": float(obs["sim_time"]),
            "thumb_goal_error_m": actual_error.tolist(),
            "thumb": actual_thumb.tolist(),
            "index": obs["bodies"]["right_index_DP"],
            "cube_median": cube_after.tolist() if cube_after is not None else None,
        })

        if cube_after is None:
            reason = "cube became invisible"
            break
        if np.linalg.norm(cube_after - original_cube) > 0.015:
            cube = cube_after
            reason = "cube moved during approach"
            break
        cube = cube_after
        if np.linalg.norm(actual_error) > 0.012:
            reason = "arm tracking error exceeded correction allowance"
            break

        # Recompute each subsequent command from the observed pose.
        if not aligned_above and np.linalg.norm(actual_error) <= 0.006:
            aligned_above = True

    thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
    index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)
    if aligned_above and np.linalg.norm(thumb - goal_final) <= 0.004:
        ready = True
        reason = "open hand positioned beside cube; closure remains"

    print(json.dumps({
        "status": reason,
        "ready_for_closure": ready,
        "sim_time": float(obs["sim_time"]),
        "cube_median": cube.tolist(),
        "cube_size_m": size,
        "thumb_goal": goal_final.tolist(),
        "thumb_goal_error_m": (thumb - goal_final).tolist(),
        "thumb_minus_cube_m": (thumb - cube).tolist(),
        "index_minus_cube_m": (index - cube).tolist(),
        "tip_gap_m": float(np.linalg.norm(index - thumb)),
        "right_fingertips": {name: obs["bodies"][name] for name in TIPS},
        "hand_pose": kin.fk(obs["joint_pos"], LINK).tolist(),
        "last_arm_targets": {name: last_targets[name] for name in ARM},
        "right_finger_joints": {
            name: float(obs["joint_pos"][name])
            for names in HAND_JOINTS["right"].values() for name in names
        },
    }))

recover()
```

Output:
```
fingertips_clear_cube': True}
approach_observed {'sim_time': 52.4, 'thumb_goal_error_m': [-0.002700000000000008, -0.00020000000000000573, -0.005039828168099669], 'thumb': [-0.0906, -0.2272, 1.1131], 'index': [-0.0146, -0.2519, 1.129], 'cube_median': [-0.0492, -0.2291, 1.0603]}
approach_geometry {'increment': 4, 'safe': True, 'position_error_m': 5.361973082777908e-05, 'rotation_error_rad': 0.0, 'minimum_checked_z_m': 1.0780599748223807, 'fingertips_clear_cube': True}
approach_observed {'sim_time': 54.4, 'thumb_goal_error_m': [-0.0029000000000000137, -9.999999999998899e-05, -0.004742449344560917], 'thumb': [-0.0908, -0.2271, 1.0733], 'index': [-0.0148, -0.2517, 1.0892], 'cube_median': [-0.0511, -0.2281, 1.0572]}
approach_geometry {'increment': 5, 'safe': False, 'position_error_m': 0.0012911091212289376, 'rotation_error_rad': 0.01140537593574218, 'minimum_checked_z_m': 1.0559549821461547, 'fingertips_clear_cube': False}
{"status": "approach stopped at geometric clearance check", "ready_for_closure": false, "sim_time": 54.4, "cube_median": [-0.0511, -0.2281, 1.0572], "cube_size_m": 0.05, "thumb_goal": [-0.08789999999999999, -0.227, 1.0629999999999997], "thumb_goal_error_m": [-0.0029000000000000137, -9.999999999998899e-05, 0.010300000000000198], "thumb_minus_cube_m": [-0.039700000000000006, 0.0010000000000000009, 0.016100000000000003], "index_minus_cube_m": [0.0363, -0.023599999999999982, 0.03200000000000003], "tip_gap_m": 0.08144918661349541, "right_fingertips": {"right_thumb_DP": [-0.0908, -0.2271, 1.0733], "right_index_DP": [-0.0148, -0.2517, 1.0892], "right_middle_DP": [-0.1106, -0.2551, 1.1073], "right_ring_DP": [-0.12, -0.2717, 1.0986], "right_pinky_DP": [-0.1294, -0.2854, 1.0898]}, "hand_pose": [[-0.26182432470686934, 0.16544398070989894, 0.9508293694956934, -0.16439280742405954], [0.49055938742387056, 0.8712513028504051, -0.016515048958055646, -0.2711973373640122], [-0.8311435894910234, 0.4621142852204363, -0.30927482863914163, 1.162364186775623], [0.0, 0.0, 0.0, 1.0]], "last_arm_targets": {"right_shoulder_pitch_joint": -1.401743842884259, "right_shoulder_roll_joint": -0.6719593635912909, "right_shoulder_yaw_joint": 1.4089275038052111, "right_elbow_joint": 1.1560773583034436, "right_wrist_roll_joint": 0.6294762911024218, "right_wrist_pitch_joint": -0.0875666810385974, "right_wrist_yaw_joint": -0.14644058968036117}, "right_finger_joints": {"right_thumb_CMC_FE": 1.8712, "right_thumb_CMC_AA": 0.2661, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": -0.0005, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.3517, "right_index_MCP_AA": 0.2908, "right_index_PIP": 0.1503, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5698, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5698, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5698, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

# Latest observation

```json
{"sim_time": 54.4, "perceived_objects": {"orange_cube": {"position": [-0.0514, -0.2373, 1.0582], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4916, 0.2308, 1.1069], "right_hand_C_MC": [-0.1644, -0.2712, 1.1624], "left_thumb_DP": [-0.3698, 0.25, 1.0985], "left_index_DP": [-0.3591, 0.2536, 1.0632], "left_middle_DP": [-0.3667, 0.2421, 1.0456], "left_ring_DP": [-0.3734, 0.2276, 1.0277], "left_pinky_DP": [-0.3762, 0.2088, 1.0319], "right_thumb_DP": [-0.0908, -0.2271, 1.0733], "right_index_DP": [-0.0148, -0.2517, 1.0892], "right_middle_DP": [-0.1106, -0.2551, 1.1073], "right_ring_DP": [-0.12, -0.2717, 1.0986], "right_pinky_DP": [-0.1294, -0.2854, 1.0898], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6472, -0.0192, 1.4459], "left_elbow_link": [-0.7651, 0.178, 1.1504], "right_elbow_link": [-0.423, -0.2541, 1.3055], "left_wrist_yaw_link": [-0.5297, 0.2203, 1.149], "right_wrist_yaw_link": [-0.2197, -0.2701, 1.1806]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9291, 0.0217, -0.3531, 0.1073], "right_hand_C_MC": [0.2099, 0.7814, 0.1426, 0.5702]}, "joint_pos": {"waist_yaw_joint": 0.0, "waist_roll_joint": 0.0007, "waist_pitch_joint": 0.3711, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0331, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.3957, "right_shoulder_roll_joint": -0.6698, "right_shoulder_yaw_joint": 1.4101, "right_elbow_joint": 1.1553, "right_wrist_roll_joint": 0.6289, "right_wrist_pitch_joint": -0.0829, "right_wrist_yaw_joint": -0.1425, "right_index_MCP_FE": 0.3517, "right_index_MCP_AA": 0.2908, "right_index_PIP": 0.1503, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5698, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5698, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 1.5698, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.8712, "right_thumb_CMC_AA": 0.2661, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": -0.0005, "right_thumb_IP": 0.03}}
```
