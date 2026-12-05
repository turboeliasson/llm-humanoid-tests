# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 9 of at most 20.

(Turns 1-2 are omitted; their effects are in the observation.)

# Your earlier turns

## Turn 3

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = list(ARM_JOINTS["right"])
link = "right_hand_C_MC"

cube = np.asarray(obs["perceived_objects"]["orange_cube"]["position"])
cube_xy = np.median(np.array([
    [-0.0663, -0.1531],
    [-0.0579, -0.1448],
    [-0.0532, -0.1533],
    cube[:2].tolist(),
]), axis=0)
goal = np.array([cube_xy[0], cube_xy[1], 1.22])

# Use the reference pinch only to define the desired hand orientation.
q_ref = dict(q0)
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
for name, value in reference.items():
    q_ref[name] = float(np.clip(value, *kin.limits[name]))

pose0 = kin.fk(q0, link)
thumb_ref = kin.position(q_ref, "right_thumb_DP")
index_ref = kin.position(q_ref, "right_index_DP")
mid_ref = (thumb_ref + index_ref) / 2
mid_local = pose0[:3, :3].T @ (mid_ref - pose0[:3, 3])

across = index_ref - thumb_ref
across /= np.linalg.norm(across)
forward = mid_ref - pose0[:3, 3]
forward -= across * np.dot(forward, across)
forward /= np.linalg.norm(forward)
normal = np.cross(forward, across)
local_basis = pose0[:3, :3].T @ np.column_stack(
    [forward, across, normal]
)

angle = np.deg2rad(30.0)
world_basis = np.column_stack([
    [np.cos(angle), 0.0, -np.sin(angle)],
    [0.0, 1.0, 0.0],
    [np.sin(angle), 0.0, np.cos(angle)],
])
rotation_goal = world_basis @ local_basis.T
base_goal = goal - rotation_goal @ mid_local

# Geometric pose IK using three fixed points on the hand base.
offsets = [
    np.array([0.0, 0.0, 0.0]),
    np.array([0.08, 0.0, 0.0]),
    np.array([0.0, 0.08, 0.0]),
]
desired = np.concatenate([
    base_goal + rotation_goal @ offset for offset in offsets
])

def landmarks(q):
    return np.concatenate([
        kin.position(q, link, offset=offset) for offset in offsets
    ])

q = dict(q0)
best_q = dict(q)
best_error = float("inf")

for iteration in range(120):
    current = landmarks(q)
    error = desired - current
    error_norm = float(np.linalg.norm(error))
    if error_norm < best_error:
        best_error = error_norm
        best_q = dict(q)
    if np.max(np.linalg.norm(error.reshape(3, 3), axis=1)) < 0.002:
        break

    jacobian = np.empty((9, len(arm)))
    for column, name in enumerate(arm):
        perturbed = dict(q)
        perturbed[name] += 1e-4
        jacobian[:, column] = (landmarks(perturbed) - current) / 1e-4

    step = np.linalg.solve(
        jacobian.T @ jacobian + 0.015**2 * np.eye(len(arm)),
        jacobian.T @ error,
    )
    step *= min(1.0, 0.10 / max(float(np.max(np.abs(step))), 1e-9))
    for name, change in zip(arm, step):
        q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

q = best_q
targets = {name: q[name] for name in arm}
predicted_center = kin.position(q, link, offset=mid_local)
center_error = float(np.linalg.norm(predicted_center - goal))
anchor_error = float(np.max(np.linalg.norm(
    (desired - landmarks(q)).reshape(3, 3), axis=1
)))
largest_change = max(abs(targets[name] - q0[name]) for name in arm)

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

safe = (
    center_error <= 0.008
    and anchor_error <= 0.006
    and minimum_z >= 1.11
    and largest_change <= 1.7
)
print("hover_check", {
    "reference_center_goal": goal.tolist(),
    "center_error_m": center_error,
    "maximum_anchor_error_m": anchor_error,
    "minimum_link_z_over_table": (
        minimum_z if np.isfinite(minimum_z) else None
    ),
    "largest_joint_change_rad": float(largest_change),
    "safe_to_move": bool(safe),
})

if safe:
    obs = robot.move_joints(targets, duration=3.0)
else:
    print("No motion: pose or clearance needs adjustment.")

actual_center = kin.position(
    obs["joint_pos"], link, offset=mid_local
)
print(json.dumps({
    "sim_time": obs["sim_time"],
    "moved": bool(safe),
    "cube": obs["perceived_objects"].get("orange_cube"),
    "reference_center_local": mid_local.tolist(),
    "actual_reference_center": actual_center.tolist(),
    "actual_center_error_m": (actual_center - goal).tolist(),
    "reference_tip_separation_m": float(
        np.linalg.norm(index_ref - thumb_ref)
    ),
    "hand_rotation": kin.fk(obs["joint_pos"], link)[:3, :3].tolist(),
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
hover_check {'reference_center_goal': [-0.0567, -0.1513, 1.22], 'center_error_m': 0.03463091511543822, 'maximum_anchor_error_m': 0.02131959422651537, 'minimum_link_z_over_table': 1.107585314398663, 'largest_joint_change_rad': 1.7196517575506027, 'safe_to_move': False}
No motion: pose or clearance needs adjustment.
{"sim_time": 5.0, "moved": false, "cube": {"position": [-0.0555, -0.1495, 1.0564], "size_m": 0.05, "source": "vision estimate (noisy)"}, "reference_center_local": [0.07214242856396627, 0.009370128385552474, 0.11038932109871323], "actual_reference_center": [-0.1913651157855447, -0.15234035130967932, 1.2128925047723291], "actual_center_error_m": [-0.1346651157855447, -0.0010403513096793326, -0.007107495227670846], "reference_tip_separation_m": 0.027749170910412683, "hand_rotation": [[0.41514102887256704, 0.14203887751805125, 0.8986005521953425], [0.2239629366827137, -0.9732948519482836, 0.050377872760132184], [0.8817588587616647, 0.18033924746224408, -0.435866119729142]], "right_bodies": {"right_hand_C_MC": [-0.3218, -0.1649, 1.1957], "right_thumb_DP": [-0.201, -0.1856, 1.239], "right_index_DP": [-0.162, -0.1545, 1.1704], "right_middle_DP": [-0.1844, -0.1415, 1.1814], "right_ring_DP": [-0.1884, -0.126, 1.1653], "right_pinky_DP": [-0.195, -0.1081, 1.1675], "right_elbow_link": [-0.5926, -0.2334, 1.1462], "right_wrist_yaw_link": [-0.3742, -0.1681, 1.2211]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -0.5697, "right_shoulder_roll_joint": -0.1866, "right_shoulder_yaw_joint": 0.0159, "right_elbow_joint": -0.2169, "right_wrist_roll_joint": 1.5694, "right_wrist_pitch_joint": 0.0167, "right_wrist_yaw_joint": -0.8556, "right_thumb_CMC_FE": 1.4005, "right_thumb_CMC_AA": 0.1437, "right_thumb_MCP_FE": -0.4929, "right_thumb_MCP_AA": 0.0749, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5479, "right_index_MCP_AA": 0.2913, "right_index_PIP": 0.2499, "right_index_DIP": 0.0299, "right_middle_MCP_FE": 0.4461, "right_middle_MCP_AA": 0.3057, "right_middle_PIP": 1.3855, "right_middle_DIP": 1.3497, "right_ring_MCP_FE": 0.0979, "right_ring_MCP_AA": 0.3002, "right_ring_PIP": 1.5499, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.0985, "right_pinky_MCP_FE": 0.0978, "right_pinky_MCP_AA": 0.3, "right_pinky_PIP": 1.5499, "right_pinky_DIP": 1.2}, "proposed_arm_targets": {"right_shoulder_pitch_joint": -1.6415334264859878, "right_shoulder_roll_joint": -0.497150548111634, "right_shoulder_yaw_joint": -0.8155206061610731, "right_elbow_joint": 1.5027517575506026, "right_wrist_roll_joint": 2.4854540316659075, "right_wrist_pitch_joint": -0.14712160861946874, "right_wrist_yaw_joint": -1.21999990940094}}
```

## Turn 4

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = list(ARM_JOINTS["right"])
link = "right_hand_C_MC"

cube = np.asarray(obs["perceived_objects"]["orange_cube"]["position"])
cube_xy = np.median(np.array([
    [-0.0663, -0.1531],
    [-0.0579, -0.1448],
    [-0.0555, -0.1495],
    [-0.0646, -0.1523],
    cube[:2].tolist(),
]), axis=0)
goal = np.array([cube_xy[0], cube_xy[1], 1.20])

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
q_ref = dict(q0)
for name, value in reference.items():
    q_ref[name] = float(np.clip(value, *kin.limits[name]))

pose0 = kin.fk(q0, link)
thumb_ref = kin.position(q_ref, "right_thumb_DP")
index_ref = kin.position(q_ref, "right_index_DP")
mid_local = pose0[:3, :3].T @ (
    (thumb_ref + index_ref) / 2 - pose0[:3, 3]
)
across_local = pose0[:3, :3].T @ (index_ref - thumb_ref)
across_local /= np.linalg.norm(across_local)

# Position plus two orientation constraints; horizontal heading remains free.
def features(q):
    pose = kin.fk(q, link)
    reach = pose[:3, :3] @ mid_local
    center = pose[:3, 3] + reach
    across = pose[:3, :3] @ across_local
    return np.r_[center, 0.08 * across[2], 0.5 * reach[2]]

desired = np.r_[goal, 0.0, -0.015]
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
    if error_norm < 0.0015:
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
    step *= min(1.0, 0.10 / max(float(np.max(np.abs(step))), 1e-9))
    for name, change in zip(arm, step):
        q[name] = float(np.clip(q[name] + change, *kin.limits[name]))

q = best_q
targets = {name: float(q[name]) for name in arm}
predicted = features(q)
center_error = float(np.linalg.norm(predicted[:3] - goal))
across_vertical = float(predicted[3] / 0.08)
center_above_base = float(predicted[4] / 0.5)
largest_change = max(abs(targets[n] - q0[n]) for n in arm)

checked_links = [
    link, "right_wrist_yaw_link", "right_elbow_link",
    "right_thumb_DP", "right_index_DP", "right_middle_DP",
    "right_ring_DP", "right_pinky_DP",
]
minimum_z = float("inf")
for fraction in np.linspace(0.0, 1.0, 61):
    sample = dict(q0)
    for name in arm:
        sample[name] += fraction * (targets[name] - q0[name])
    for body in checked_links:
        point = kin.position(sample, body)
        if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
            minimum_z = min(minimum_z, float(point[2]))

safe = (
    center_error <= 0.008
    and abs(across_vertical) <= 0.20
    and -0.060 <= center_above_base <= -0.005
    and minimum_z >= 1.10
    and largest_change <= 2.0
)
print("hover_check", {
    "goal": goal.tolist(),
    "center_error_m": center_error,
    "pinch_axis_vertical_component": across_vertical,
    "center_above_hand_base_m": center_above_base,
    "minimum_link_z_over_table": (
        minimum_z if np.isfinite(minimum_z) else None
    ),
    "largest_joint_change_rad": float(largest_change),
    "safe_to_move": bool(safe),
})

if safe:
    obs = robot.move_joints(targets, duration=4.0)
else:
    print("No motion: hover constraints were not satisfied.")

actual_center = kin.position(
    obs["joint_pos"], link, offset=mid_local
)
actual_ref = dict(obs["joint_pos"])
for name in reference:
    actual_ref[name] = q_ref[name]

print(json.dumps({
    "sim_time": obs["sim_time"],
    "moved": bool(safe),
    "cube": obs["perceived_objects"].get("orange_cube"),
    "reference_center_local": mid_local.tolist(),
    "reference_across_local": across_local.tolist(),
    "actual_reference_center": actual_center.tolist(),
    "actual_center_error_m": (actual_center - goal).tolist(),
    "reference_fingertips": {
        name: kin.position(actual_ref, name).tolist()
        for name in ["right_thumb_DP", "right_index_DP"]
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
hover_check {'goal': [-0.0646, -0.151, 1.2], 'center_error_m': 1.8387082112772845e-05, 'pinch_axis_vertical_component': 2.2829861672096774e-06, 'center_above_hand_base_m': -0.03000432135066313, 'minimum_link_z_over_table': 1.1340799836627464, 'largest_joint_change_rad': 0.8667753162196753, 'safe_to_move': True}
{"sim_time": 9.0, "moved": true, "cube": {"position": [-0.0573, -0.1489, 1.0619], "size_m": 0.05, "source": "vision estimate (noisy)"}, "reference_center_local": [0.07214242856396627, 0.009370128385552474, 0.11038932109871323], "reference_across_local": [-0.288252607358621, -0.013633415395163889, 0.9574573433504072], "actual_reference_center": [-0.06615529247096306, -0.15117714078060351, 1.1915730507263862], "actual_center_error_m": [-0.00155529247096306, -0.00017714078060351857, -0.00842694927361376], "reference_fingertips": {"right_thumb_DP": [-0.07731922480894858, -0.14294155133052766, 1.1917877201428826], "right_index_DP": [-0.05499137532129171, -0.159412717502044, 1.1913584089083291]}, "hand_rotation": [[0.28229351255038837, 0.2401240546558578, 0.9287900090058318], [0.8783466530570546, 0.3246286780117402, -0.35088966312513836], [-0.38576895360987656, 0.9148534396794068, -0.1192716220967765]], "right_bodies": {"right_hand_C_MC": [-0.1913, -0.1789, 1.224], "right_thumb_DP": [-0.075, -0.1212, 1.2219], "right_index_DP": [-0.0322, -0.1899, 1.1948], "right_middle_DP": [-0.0572, -0.183, 1.1838], "right_ring_DP": [-0.0612, -0.2013, 1.1711], "right_pinky_DP": [-0.0702, -0.2022, 1.1542], "right_elbow_link": [-0.4506, -0.2724, 1.268], "right_wrist_yaw_link": [-0.2453, -0.1584, 1.2312]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.193, "right_shoulder_roll_joint": -0.604, "right_shoulder_yaw_joint": 0.6094, "right_elbow_joint": 0.3938, "right_wrist_roll_joint": 0.7068, "right_wrist_pitch_joint": 0.4583, "right_wrist_yaw_joint": -0.8058, "right_thumb_CMC_FE": 1.4063, "right_thumb_CMC_AA": 0.1357, "right_thumb_MCP_FE": -0.4931, "right_thumb_MCP_AA": 0.0734, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5506, "right_index_MCP_AA": 0.2929, "right_index_PIP": 0.2501, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4488, "right_middle_MCP_AA": 0.3072, "right_middle_PIP": 1.3853, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 0.1007, "right_ring_MCP_AA": 0.3019, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1017, "right_pinky_MCP_FE": 0.1005, "right_pinky_MCP_AA": 0.302, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2}, "proposed_arm_targets": {"right_shoulder_pitch_joint": -1.1989857876877383, "right_shoulder_roll_joint": -0.605859824046036, "right_shoulder_yaw_joint": 0.6077118148667727, "right_elbow_joint": 0.39234130936806416, "right_wrist_roll_joint": 0.7026246837803246, "right_wrist_pitch_joint": 0.4508007798703186, "right_wrist_yaw_joint": -0.807616210992326}}
```

## Turn 5

```python
import json
import itertools

obs = robot.observe()
q0 = dict(obs["joint_pos"])
link = "right_hand_C_MC"
center_local = np.array([
    0.07214242856396627, 0.009370128385552474, 0.11038932109871323
])
center = kin.position(q0, link, offset=center_local)
base = kin.position(q0, link)
desired_tip_z = float(center[2] + 0.025)

targets = {}
predicted_tips = {}

# Use geometry to select compact, elevated poses for the unused fingers.
for finger in ["middle", "ring", "pinky"]:
    names = [
        f"right_{finger}_MCP_FE",
        f"right_{finger}_PIP",
        f"right_{finger}_DIP",
    ]
    grids = [
        [q0[names[0]], 0.0, 0.4, 0.8, 1.2, 1.6],
        [q0[names[1]], 0.4, 0.8, 1.2, 1.6, 1.75],
        [q0[names[2]], 0.3, 0.6, 1.0, 1.3, 1.45],
    ]
    grids = [
        sorted(set(float(np.clip(v, *kin.limits[name])) for v in values))
        for name, values in zip(names, grids)
    ]

    best = None
    for values in itertools.product(*grids):
        candidate = dict(q0)
        candidate.update(dict(zip(names, values)))
        tip = kin.position(candidate, f"right_{finger}_DP")
        height_deficit = max(0.0, desired_tip_z - float(tip[2]))
        compactness = float(np.sum((tip - base) ** 2))
        joint_change = sum(
            (value - q0[name]) ** 2
            for name, value in zip(names, values)
        )
        score = 10.0 * height_deficit + compactness + 0.0003 * joint_change
        if best is None or score < best[0]:
            best = (score, dict(zip(names, values)), tip)

    targets.update(best[1])
    predicted_tips[f"right_{finger}_DP"] = best[2]

checked_links = [
    link, "right_wrist_yaw_link",
    "right_thumb_DP", "right_index_DP", "right_middle_DP",
    "right_ring_DP", "right_pinky_DP",
]
minimum_z = float("inf")
for fraction in np.linspace(0.0, 1.0, 41):
    sample = dict(q0)
    for name, value in targets.items():
        sample[name] += fraction * (value - q0[name])
    for body in checked_links:
        point = kin.position(sample, body)
        if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
            minimum_z = min(minimum_z, float(point[2]))

safe = minimum_z >= 1.095
print("finger_retraction_check", {
    "minimum_link_z_over_table": float(minimum_z),
    "desired_unused_tip_z": desired_tip_z,
    "predicted_tips": {
        name: position.tolist()
        for name, position in predicted_tips.items()
    },
    "safe_to_move": bool(safe),
})

if safe:
    obs = robot.move_joints(targets, duration=1.5)
    print("finger_tracking", {
        name: {
            "target": float(value),
            "actual": float(obs["joint_pos"][name]),
        }
        for name, value in targets.items()
    })
    print("tip_position_errors_m", {
        name: (np.asarray(obs["bodies"][name]) - expected).tolist()
        for name, expected in predicted_tips.items()
    })
else:
    print("No motion: finger sweep has insufficient table clearance.")

actual_center = kin.position(
    obs["joint_pos"], link, offset=center_local
)
print(json.dumps({
    "sim_time": obs["sim_time"],
    "moved": bool(safe),
    "cube": obs["perceived_objects"].get("orange_cube"),
    "actual_reference_center": actual_center.tolist(),
    "reference_center_drift_m": (actual_center - center).tolist(),
    "unused_tip_height_relative_to_reference_m": {
        finger: float(
            np.asarray(obs["bodies"][f"right_{finger}_DP"])[2]
            - actual_center[2]
        )
        for finger in ["middle", "ring", "pinky"]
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
        for name in list(ARM_JOINTS["right"]) + [
            joint for finger in HAND_JOINTS["right"].values()
            for joint in finger
        ]
    },
}))
```

Output:
```
927275065978, 1.180021268822455], 'right_pinky_DP': [-0.13656369859756667, -0.1726531205735044, 1.1635047462029016]}, 'safe_to_move': True}
finger_tracking {'right_middle_MCP_FE': {'target': 1.5707999467849731, 'actual': 1.5699}, 'right_middle_PIP': {'target': 1.7452999353408813, 'actual': 1.7449}, 'right_middle_DIP': {'target': 1.3496, 'actual': 1.3496}, 'right_ring_MCP_FE': {'target': 1.5707999467849731, 'actual': 1.5697}, 'right_ring_PIP': {'target': 1.7452999353408813, 'actual': 1.745}, 'right_ring_DIP': {'target': 1.2, 'actual': 1.2}, 'right_pinky_MCP_FE': {'target': 1.5707999467849731, 'actual': 1.5697}, 'right_pinky_PIP': {'target': 1.7452999353408813, 'actual': 1.745}, 'right_pinky_DIP': {'target': 1.2, 'actual': 1.2}}
tip_position_errors_m {'right_middle_DP': [9.382113649138157e-05, -7.168992617209713e-05, 1.0825361302257974e-05], 'right_ring_DP': [0.0001485833267587111, -3.0727249340223306e-05, 7.873117754497727e-05], 'right_pinky_DP': [6.369859756666374e-05, -0.00014687942649560526, -4.74620290158434e-06]}
{"sim_time": 10.5, "moved": true, "cube": {"position": [-0.0533, -0.1461, 1.0614], "size_m": 0.05, "source": "vision estimate (noisy)"}, "actual_reference_center": [-0.06610488087657829, -0.15126778918526723, 1.1916215203618814], "reference_center_drift_m": [5.0411594384777714e-05, -9.064840466371793e-05, 4.846963549520744e-05], "unused_tip_height_relative_to_reference_m": {"middle": 0.006678479638118517, "ring": -0.011521520361881477, "pinky": -0.028121520361881425}, "hand_rotation": [[0.2824720019982421, 0.23999875075751426, 0.928768128973044], [0.8780317501635461, 0.3252623553704869, -0.35109090429712425], [-0.38635471981820785, 0.9146612247816047, -0.11884904660230931]], "right_bodies": {"right_hand_C_MC": [-0.1913, -0.1789, 1.2241], "right_thumb_DP": [-0.0749, -0.1212, 1.2219], "right_index_DP": [-0.0322, -0.19, 1.1949], "right_middle_DP": [-0.1176, -0.1688, 1.1983], "right_ring_DP": [-0.1275, -0.1718, 1.1801], "right_pinky_DP": [-0.1365, -0.1728, 1.1635], "right_elbow_link": [-0.4506, -0.2724, 1.268], "right_wrist_yaw_link": [-0.2453, -0.1584, 1.2312]}, "right_arm_and_hand_joints": {"right_shoulder_pitch_joint": -1.1932, "right_shoulder_roll_joint": -0.6041, "right_shoulder_yaw_joint": 0.6096, "right_elbow_joint": 0.394, "right_wrist_roll_joint": 0.7063, "right_wrist_pitch_joint": 0.4584, "right_wrist_yaw_joint": -0.8058, "right_thumb_CMC_FE": 1.4064, "right_thumb_CMC_AA": 0.1356, "right_thumb_MCP_FE": -0.4931, "right_thumb_MCP_AA": 0.0734, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.5507, "right_index_MCP_AA": 0.2929, "right_index_PIP": 0.2501, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5699, "right_middle_MCP_AA": 0.307, "right_middle_PIP": 1.7449, "right_middle_DIP": 1.3496, "right_ring_MCP_FE": 1.5697, "right_ring_MCP_AA": 0.3017, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_pinky_CMC": 0.1004, "right_pinky_MCP_FE": 1.5697, "right_pinky_MCP_AA": 0.3018, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2}}
```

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

# Latest observation

```json
{"sim_time": 18.5, "perceived_objects": {"orange_cube": {"position": [-0.0555, -0.1531, 1.0682], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4917, 0.2308, 1.1076], "right_hand_C_MC": [-0.151, -0.1875, 1.1573], "left_thumb_DP": [-0.3699, 0.2499, 1.0996], "left_index_DP": [-0.359, 0.2534, 1.0644], "left_middle_DP": [-0.3666, 0.2418, 1.0467], "left_ring_DP": [-0.3732, 0.2273, 1.0288], "left_pinky_DP": [-0.376, 0.2086, 1.0331], "right_thumb_DP": [-0.0767, -0.1102, 1.0836], "right_index_DP": [-0.011, -0.1637, 1.0792], "right_middle_DP": [-0.095, -0.1734, 1.104], "right_ring_DP": [-0.1043, -0.1898, 1.0952], "right_pinky_DP": [-0.1136, -0.2035, 1.0863], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6487, -0.0184, 1.4465], "left_elbow_link": [-0.7654, 0.1782, 1.1502], "right_elbow_link": [-0.4118, -0.193, 1.2983], "left_wrist_yaw_link": [-0.53, 0.2204, 1.1495], "right_wrist_yaw_link": [-0.2069, -0.1853, 1.1734]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9286, 0.0213, -0.355, 0.1062], "right_hand_C_MC": [0.208, 0.7702, 0.1354, 0.5875]}, "joint_pos": {"waist_yaw_joint": -0.0005, "waist_roll_joint": -0.0016, "waist_pitch_joint": 0.3671, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0332, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.4441, "right_shoulder_roll_joint": -0.3919, "right_shoulder_yaw_joint": 1.2821, "right_elbow_joint": 1.3197, "right_wrist_roll_joint": 0.4815, "right_wrist_pitch_joint": 0.034, "right_wrist_yaw_joint": -0.2173, "right_index_MCP_FE": 0.5514, "right_index_MCP_AA": 0.2914, "right_index_PIP": 0.2502, "right_index_DIP": 0.03, "right_middle_MCP_FE": 1.5708, "right_middle_MCP_AA": 0.3113, "right_middle_PIP": 1.7453, "right_middle_DIP": 1.3496, "right_pinky_CMC": 0.1013, "right_pinky_MCP_FE": 1.5699, "right_pinky_MCP_AA": 0.3006, "right_pinky_PIP": 1.745, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 1.5699, "right_ring_MCP_AA": 0.3004, "right_ring_PIP": 1.745, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.3853, "right_thumb_CMC_AA": 0.1452, "right_thumb_MCP_FE": -0.4956, "right_thumb_MCP_AA": 0.0818, "right_thumb_IP": 0.03}}
```
