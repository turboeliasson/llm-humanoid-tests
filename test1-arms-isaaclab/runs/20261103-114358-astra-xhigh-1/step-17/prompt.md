# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 17 of at most 20.

(Turns 1-10 are omitted; their effects are in the observation.)

# Your earlier turns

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

## Turn 12

```python
import json

def measure_cube(first):
    readings = [first] + [robot.observe() for _ in range(4)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    median = np.median(np.asarray(points), axis=0) if points else None
    return readings[-1], median, points

obs, cube_before, samples_before = measure_cube(robot.observe())
q0 = dict(obs["joint_pos"])
base_before = kin.position(q0, "right_hand_C_MC")

targets = {
    "right_thumb_CMC_FE": 1.70,
    "right_thumb_CMC_AA": 0.21,
    "right_thumb_MCP_FE": -0.49308,
    "right_thumb_MCP_AA": 0.04499,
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
tips = ["right_thumb_DP", "right_index_DP"]
predicted_q = dict(q0)
predicted_q.update(targets)
predicted_tips = {
    name: kin.position(predicted_q, name) for name in tips
}

minimum_z = float("inf")
maximum_tip_motion = 0.0
minimum_gap = float("inf")
for fraction in np.linspace(0.0, 1.0, 31):
    sample = dict(q0)
    for name, target in targets.items():
        sample[name] += fraction * (target - q0[name])
    positions = [kin.position(sample, name) for name in tips]
    minimum_gap = min(
        minimum_gap, float(np.linalg.norm(positions[1] - positions[0]))
    )
    for name, point in zip(tips, positions):
        minimum_z = min(minimum_z, float(point[2]))
        maximum_tip_motion = max(
            maximum_tip_motion,
            float(np.linalg.norm(point - kin.position(q0, name))),
        )

safe = (
    cube_before is not None
    and minimum_z >= 1.055
    and minimum_gap >= 0.025
    and maximum_tip_motion <= 0.025
)
print("gentle_tightening_check", {
    "minimum_tip_z_m": minimum_z,
    "minimum_geometric_tip_gap_m": minimum_gap,
    "maximum_geometric_tip_motion_m": maximum_tip_motion,
    "safe_to_move": bool(safe),
})

if safe:
    # Preserve the existing arm targets while increasing pinch closure.
    obs = robot.move_joints(targets, duration=1.2)
else:
    print("No motion: tightening clearance or movement checks failed.")

obs, cube_after, samples_after = measure_cube(obs)
base_after = kin.position(obs["joint_pos"], "right_hand_C_MC")
actual_tips = {
    name: np.asarray(obs["bodies"][name], dtype=float) for name in tips
}
state = {
    "moved": bool(safe),
    "sim_time": float(obs["sim_time"]),
    "cube_before_median": (
        cube_before.tolist() if cube_before is not None else None
    ),
    "cube_after_median": (
        cube_after.tolist() if cube_after is not None else None
    ),
    "cube_samples_before": samples_before,
    "cube_samples_after": samples_after,
    "cube_displacement_m": (
        (cube_after - cube_before).tolist()
        if cube_after is not None and cube_before is not None else None
    ),
    "estimated_cube_bottom_clearance_m": (
        float(cube_after[2] - 0.025 - 1.035)
        if cube_after is not None else None
    ),
    "hand_base_displacement_m": (base_after - base_before).tolist(),
    "hand_pose": kin.fk(
        obs["joint_pos"], "right_hand_C_MC"
    ).tolist(),
    "actual_fingertips": {
        name: point.tolist() for name, point in actual_tips.items()
    },
    "actual_tip_midpoint": (
        (actual_tips[tips[0]] + actual_tips[tips[1]]) / 2
    ).tolist(),
    "actual_tip_gap_m": float(np.linalg.norm(
        actual_tips[tips[1]] - actual_tips[tips[0]]
    )),
    "finger_targets": targets,
    "finger_actual_minus_target_rad": {
        name: float(obs["joint_pos"][name] - target)
        for name, target in targets.items()
    },
    "right_bodies": {
        name: np.asarray(position).tolist()
        for name, position in obs["bodies"].items()
        if name.startswith("right_")
    },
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
```

Output:
```
-0.0769, -0.155, 1.0638], [-0.0749, -0.1615, 1.068], [-0.068, -0.1497, 1.0666], [-0.0645, -0.1493, 1.0724], [-0.0816, -0.1502, 1.0684]], "cube_samples_after": [[-0.0702, -0.1565, 1.067], [-0.0707, -0.1602, 1.0556], [-0.0728, -0.1624, 1.0705], [-0.0737, -0.1579, 1.0608], [-0.0748, -0.1584, 1.0577]], "cube_displacement_m": [0.0020999999999999908, -0.008200000000000013, -0.007200000000000095], "estimated_cube_bottom_clearance_m": 0.0008000000000001339, "hand_base_displacement_m": [0.00010919563478425931, 0.000293248378523181, 0.00030059660846615266], "hand_pose": [[-0.23477667628795626, 0.16401161966312713, 0.958112871225492, -0.15165985321750527], [0.4828760409448083, 0.8751227180139042, -0.03148100364877945, -0.18630895421166752], [-0.8436295379570423, 0.45525879794840524, -0.2846556318714963, 1.1713557346785197], [0.0, 0.0, 0.0, 1.0]], "actual_fingertips": {"right_thumb_DP": [-0.0841, -0.123, 1.0857], "right_index_DP": [-0.0419, -0.1507, 1.083]}, "actual_tip_midpoint": [-0.063, -0.13685, 1.0843500000000001], "actual_tip_gap_m": 0.050551162202267914, "finger_targets": {"right_thumb_CMC_FE": 1.7, "right_thumb_CMC_AA": 0.21, "right_thumb_MCP_FE": -0.49308, "right_thumb_MCP_AA": 0.04499, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03}, "finger_actual_minus_target_rad": {"right_thumb_CMC_FE": -0.06499999999999995, "right_thumb_CMC_AA": -0.0708, "right_thumb_MCP_FE": -0.030519999999999936, "right_thumb_MCP_AA": 0.016009999999999996, "right_thumb_IP": 0.0, "right_index_MCP_FE": -0.0655, "right_index_MCP_AA": 0.0012000000000000344, "right_index_PIP": -0.03980000000000006, "right_index_DIP": -0.012799999999999999}, "right_bodies": {"right_hand_C_MC": [-0.1517, -0.1863, 1.1714], "right_thumb_DP": [-0.0841, -0.123, 1.0857], "right_index_DP": [-0.0419, -0.1507, 1.083], "right_middle_DP": [-0.0963, -0.1715, 1.1174], "right_ring_DP": [-0.1059, -0.1897, 1.1085], "right_pinky_DP": [-0.1151, -0.2018, 1.0998], "right_elbow_link": [-0.4118, -0.223, 1.3079], "right_wrist_yaw_link": [-0.2074, -0.1843, 1.1881]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.4483, "right_shoulder_roll_joint": -0.5292, "right_shoulder_yaw_joint": 1.2731, "right_elbow_joint": 1.0148, "right_wrist_roll_joint": 0.4978, "right_wrist_pitch_joint": 0.209, "right_wrist_yaw_joint": -0.2525, "right_thumb_CMC_FE": 1.635, "right_thumb_CMC_AA": 0.1392, "right_thumb_MCP_FE": -0.5236, "right_thumb_MCP_AA": 0.061, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.8845, "right_index_MCP_AA": 0.2912, "right_index_PIP": 0.5102, "right_index_DIP": 0.0172, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5708, "right_ring_MCP_AA": 0.3372, "right_ring_PIP": 1.7453, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

## Turn 13

```python
import json

def measure_cube(first):
    readings = [first] + [robot.observe() for _ in range(4)]
    points = [
        r["perceived_objects"]["orange_cube"]["position"]
        for r in readings
        if "orange_cube" in r["perceived_objects"]
    ]
    center = np.median(np.asarray(points), axis=0) if points else None
    return readings[-1], center, points

obs, cube_before, samples_before = measure_cube(robot.observe())
q0 = dict(obs["joint_pos"])
link = "right_hand_C_MC"
base_before = kin.position(q0, link)
tips = ["right_thumb_DP", "right_index_DP"]

targets = {
    "right_thumb_CMC_FE": 1.40,
    "right_thumb_CMC_AA": 0.14,
    "right_thumb_MCP_FE": -0.49,
    "right_thumb_MCP_AA": 0.06,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.55,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.25,
    "right_index_DIP": 0.03,
}
targets = {
    name: float(np.clip(value, *kin.limits[name]))
    for name, value in targets.items()
}

minimum_z = float("inf")
maximum_motion = 0.0
gaps = []
predicted_q = dict(q0)
predicted_q.update(targets)

for fraction in np.linspace(0.0, 1.0, 31):
    sample = dict(q0)
    for name, target in targets.items():
        sample[name] += fraction * (target - q0[name])
    positions = [kin.position(sample, name) for name in tips]
    gaps.append(float(np.linalg.norm(positions[1] - positions[0])))
    for name, point in zip(tips, positions):
        minimum_z = min(minimum_z, float(point[2]))
        maximum_motion = max(
            maximum_motion,
            float(np.linalg.norm(point - kin.position(q0, name))),
        )

safe = (
    cube_before is not None
    and cube_before[2] <= 1.080
    and minimum_z >= 1.055
    and maximum_motion <= 0.045
    and min(gaps) >= gaps[0] - 0.002
    and gaps[-1] >= 0.075
)
print("reopening_check", {
    "safe_to_move": bool(safe),
    "minimum_fingertip_z_m": minimum_z,
    "maximum_fingertip_motion_m": maximum_motion,
    "initial_gap_m": gaps[0],
    "predicted_final_gap_m": gaps[-1],
})

if safe:
    obs = robot.move_joints(targets, duration=1.5)
else:
    print("No motion: reopening checks failed.")

obs, cube_after, samples_after = measure_cube(obs)
q_actual = dict(obs["joint_pos"])
actual_tips = {
    name: np.asarray(obs["bodies"][name], dtype=float)
    for name in tips
}

# Reference geometry for recentering on the next turn, not a grip command.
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
q_reference = dict(q_actual)
q_reference.update({
    name: float(np.clip(value, *kin.limits[name]))
    for name, value in reference.items()
})
reference_tips = [kin.position(q_reference, name) for name in tips]
reference_midpoint = (reference_tips[0] + reference_tips[1]) / 2
pose = kin.fk(q_actual, link)
reference_midpoint_local = (
    pose[:3, :3].T @ (reference_midpoint - pose[:3, 3])
)

print(json.dumps({
    "moved": bool(safe),
    "sim_time": float(obs["sim_time"]),
    "cube_before_median": (
        cube_before.tolist() if cube_before is not None else None
    ),
    "cube_after_median": (
        cube_after.tolist() if cube_after is not None else None
    ),
    "cube_samples_after": samples_after,
    "hand_base_displacement_m": (
        pose[:3, 3] - base_before
    ).tolist(),
    "hand_pose": pose.tolist(),
    "actual_fingertips": {
        name: point.tolist() for name, point in actual_tips.items()
    },
    "actual_gap_m": float(np.linalg.norm(
        actual_tips[tips[1]] - actual_tips[tips[0]]
    )),
    "actual_minus_predicted_fingertips_m": {
        name: (
            actual_tips[name] - kin.position(predicted_q, name)
        ).tolist() for name in tips
    },
    "finger_actual_minus_target_rad": {
        name: float(q_actual[name] - target)
        for name, target in targets.items()
    },
    "reference_closed_fingertips": [
        point.tolist() for point in reference_tips
    ],
    "reference_closed_midpoint": reference_midpoint.tolist(),
    "reference_closed_midpoint_local": reference_midpoint_local.tolist(),
    "right_bodies": {
        name: np.asarray(point).tolist()
        for name, point in obs["bodies"].items()
        if name.startswith("right_")
    },
    "right_arm_and_hand_joints": {
        name: float(q_actual[name])
        for name in list(ARM_JOINTS["right"]) + [
            joint for finger in HAND_JOINTS["right"].values()
            for joint in finger
        ]
    },
}))
```

Output:
```
0734, -0.1609, 1.0658], "cube_samples_after": [[-0.0694, -0.1594, 1.0567], [-0.0673, -0.1684, 1.0629], [-0.0734, -0.1639, 1.0672], [-0.0734, -0.1609, 1.0667], [-0.0748, -0.1517, 1.0658]], "hand_base_displacement_m": [-9.339868955368646e-05, -0.0005638695400279892, 0.0001340306858543805], "hand_pose": [[-0.23391114099756802, 0.16510973495256315, 0.9581359644566115, -0.15175325190705896], [0.48228489332201874, 0.8753885625710404, -0.03310955592205401, -0.1868728237516955], [-0.8442079221092639, 0.4543498608136108, -0.2843930155192828, 1.171489765364374], [0.0, 0.0, 0.0, 1.0]], "actual_fingertips": {"right_thumb_DP": [-0.0797, -0.1102, 1.0953], "right_index_DP": [-0.0127, -0.1624, 1.0918]}, "actual_gap_m": 0.0850064115228963, "actual_minus_predicted_fingertips_m": {"right_thumb_DP": [-0.00021605477019978614, -0.0008671671349712445, -0.00022244197447984781], "right_index_DP": [-0.00012016213758521063, -0.0007635186785222015, 0.00011187092647135799]}, "finger_actual_minus_target_rad": {"right_thumb_CMC_FE": 0.0040000000000000036, "right_thumb_CMC_AA": -0.0021000000000000185, "right_thumb_MCP_FE": 0.00029999999999996696, "right_thumb_MCP_AA": -0.0007999999999999952, "right_thumb_IP": 0.0, "right_index_MCP_FE": 0.0015999999999999348, "right_index_MCP_AA": 0.0006000000000000449, "right_index_PIP": 0.00030000000000002247, "right_index_DIP": 0.0}, "reference_closed_fingertips": [[-0.07494555566376854, -0.14499778105686836, 1.083937531142689], [-0.04768064343063619, -0.150066314441503, 1.0829623304764397]], "reference_closed_midpoint": [-0.06131309954720236, -0.14753204774918569, 1.0834499308095644], "reference_closed_midpoint_local": [0.07214242851944719, 0.009370128364440598, 0.11038932101870307], "right_bodies": {"right_hand_C_MC": [-0.1518, -0.1868, 1.1715], "right_thumb_DP": [-0.0797, -0.1102, 1.0953], "right_index_DP": [-0.0127, -0.1624, 1.0918], "right_middle_DP": [-0.0964, -0.1722, 1.1176], "right_ring_DP": [-0.1058, -0.1889, 1.1088], "right_pinky_DP": [-0.1152, -0.2025, 1.1], "right_elbow_link": [-0.4119, -0.2232, 1.308], "right_wrist_yaw_link": [-0.2075, -0.1848, 1.1882]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.4483, "right_shoulder_roll_joint": -0.5295, "right_shoulder_yaw_joint": 1.2732, "right_elbow_joint": 1.015, "right_wrist_roll_joint": 0.4974, "right_wrist_pitch_joint": 0.2098, "right_wrist_yaw_joint": -0.2528, "right_thumb_CMC_FE": 1.404, "right_thumb_CMC_AA": 0.1379, "right_thumb_MCP_FE": -0.4897, "right_thumb_MCP_AA": 0.0592, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5516, "right_index_MCP_AA": 0.2906, "right_index_PIP": 0.2503, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.745, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5708, "right_ring_MCP_AA": 0.3031, "right_ring_PIP": 1.7452, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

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

# Latest observation

```json
{"sim_time": 31.9, "perceived_objects": {"orange_cube": {"position": [-0.0782, -0.1626, 1.0524], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4925, 0.2316, 1.1091], "right_hand_C_MC": [-0.1679, -0.2033, 1.152], "left_thumb_DP": [-0.3707, 0.251, 1.1017], "left_index_DP": [-0.3597, 0.2545, 1.0666], "left_middle_DP": [-0.3671, 0.2428, 1.0489], "left_ring_DP": [-0.3736, 0.2283, 1.031], "left_pinky_DP": [-0.3764, 0.2095, 1.0353], "right_thumb_DP": [-0.0944, -0.1407, 1.0706], "right_index_DP": [-0.0514, -0.1672, 1.0686], "right_middle_DP": [-0.1109, -0.1891, 1.1], "right_ring_DP": [-0.1198, -0.2063, 1.0908], "right_pinky_DP": [-0.1286, -0.218, 1.0818], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6509, -0.0176, 1.4474], "left_elbow_link": [-0.7664, 0.1784, 1.1502], "right_elbow_link": [-0.4238, -0.2346, 1.2963], "left_wrist_yaw_link": [-0.531, 0.2211, 1.1508], "right_wrist_yaw_link": [-0.2242, -0.202, 1.1667]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9277, 0.0198, -0.3574, 0.1062], "right_hand_C_MC": [0.2045, 0.7637, 0.1464, 0.5946]}, "joint_pos": {"waist_yaw_joint": 0.0018, "waist_roll_joint": -0.0026, "waist_pitch_joint": 0.3615, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0332, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0981, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.3674, "right_shoulder_roll_joint": -0.5619, "right_shoulder_yaw_joint": 1.2739, "right_elbow_joint": 1.0139, "right_wrist_roll_joint": 0.489, "right_wrist_pitch_joint": 0.1071, "right_wrist_yaw_joint": -0.3046, "right_index_MCP_FE": 0.8331, "right_index_MCP_AA": 0.2927, "right_index_PIP": 0.4952, "right_index_DIP": 0.0204, "right_middle_MCP_FE": 1.5709, "right_middle_MCP_AA": 0.3429, "right_middle_PIP": 1.7454, "right_middle_DIP": 1.3496, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 1.5708, "right_ring_MCP_AA": 0.3491, "right_ring_PIP": 1.7453, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.6476, "right_thumb_CMC_AA": 0.1803, "right_thumb_MCP_FE": -0.5237, "right_thumb_MCP_AA": 0.0648, "right_thumb_IP": 0.03}}
```
