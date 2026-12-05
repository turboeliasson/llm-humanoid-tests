from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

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
