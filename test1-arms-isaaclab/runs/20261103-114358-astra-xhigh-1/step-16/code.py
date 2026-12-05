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
