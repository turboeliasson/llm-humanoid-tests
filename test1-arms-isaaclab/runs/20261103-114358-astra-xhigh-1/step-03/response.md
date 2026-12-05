I’ll orient the pinch horizontally and move above the cube, checking clearance before moving and the actual hand position afterward.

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