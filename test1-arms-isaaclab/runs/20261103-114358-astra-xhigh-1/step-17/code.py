from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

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
