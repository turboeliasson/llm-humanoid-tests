I’ll bring the right hand to a clear position above the table and check its actual position before approaching the cube.

```python
import json

obs = robot.observe()
q0 = obs["joint_pos"]
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
target = np.array([-0.18, cube[1], 1.23])
link = "right_hand_C_MC"
arm = ARM_JOINTS["right"]

targets, ik_error = kin.ik_position(
    q0, link, target, arm, offset=PALM_POINT["right"]
)

checked_links = [
    "right_hand_C_MC", "right_wrist_yaw_link",
    "right_thumb_DP", "right_index_DP", "right_middle_DP",
    "right_ring_DP", "right_pinky_DP"
]
clearance_ok = True
minimum_z = float("inf")
for fraction in np.linspace(0.0, 1.0, 31):
    q = dict(q0)
    for name, value in targets.items():
        q[name] = q0[name] + fraction * (value - q0[name])
    for body in checked_links:
        p = kin.position(q, body)
        if -0.24 <= p[0] <= 0.32 and abs(p[1]) <= 0.46:
            minimum_z = min(minimum_z, float(p[2]))
            if p[2] < 1.095:
                clearance_ok = False

print("approach_check", {
    "ik_error_m": float(ik_error),
    "clearance_ok": clearance_ok,
    "minimum_link_z_over_table": (
        minimum_z if np.isfinite(minimum_z) else None
    )
})

if ik_error <= 0.015 and clearance_ok:
    obs = robot.move_joints(targets, duration=2.5)
    actual = np.array(hand_point(obs, "right"))
    print("actual_pinch", actual.tolist())
    print("target_error_m", (actual - target).tolist())
else:
    print("No motion: approach needs adjustment.")

print(json.dumps({
    "sim_time": obs["sim_time"],
    "cube": obs["perceived_objects"].get("orange_cube"),
    "pinch": np.asarray(hand_point(obs, "right")).tolist(),
    "palm_offset": np.asarray(PALM_POINT["right"]).tolist(),
    "right_bodies": {
        k: np.asarray(v).tolist()
        for k, v in obs["bodies"].items() if k.startswith("right_")
    },
    "hand_rotation": kin.fk(
        obs["joint_pos"], link
    )[:3, :3].tolist(),
    "joints": {
        k: float(v) for k, v in obs["joint_pos"].items()
        if k.startswith("right_") or k in WAIST_JOINTS
    }
}))
```