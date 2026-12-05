I’ll make a slow 2 cm verification lift while maintaining the finger targets, then check whether the cube follows the hand.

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