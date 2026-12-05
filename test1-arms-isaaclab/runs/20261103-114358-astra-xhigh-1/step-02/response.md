I’ll open the thumb-index pinch while the hand is above the table, then measure the actual aperture before approaching the cube.

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
targets = {
    "right_thumb_CMC_FE": 1.40,
    "right_index_MCP_FE": 0.55,
    "right_index_PIP": 0.25,
}
for name in targets:
    lo, hi = kin.limits[name]
    targets[name] = float(np.clip(targets[name], lo, hi))

links = [
    "right_hand_C_MC", "right_thumb_DP", "right_index_DP",
    "right_middle_DP", "right_ring_DP", "right_pinky_DP",
]
minimum_z = float("inf")
for fraction in np.linspace(0.0, 1.0, 25):
    q = dict(q0)
    for name, value in targets.items():
        q[name] = q0[name] + fraction * (value - q0[name])
    for link in links:
        minimum_z = min(minimum_z, float(kin.position(q, link)[2]))

q_expected = dict(q0)
q_expected.update(targets)
expected = {
    link: kin.position(q_expected, link)
    for link in links
}
print("opening_check", {
    "minimum_link_z": minimum_z,
    "predicted_tip_separation_m": float(np.linalg.norm(
        expected["right_thumb_DP"] - expected["right_index_DP"]
    )),
})

if minimum_z >= 1.10:
    obs = robot.move_joints(targets, duration=1.0)
    print("opening_tracking", {
        name: {
            "target": value,
            "actual": float(obs["joint_pos"][name]),
        }
        for name, value in targets.items()
    })
    print("fingertip_position_errors_m", {
        link: (
            np.asarray(obs["bodies"][link]) - expected[link]
        ).tolist()
        for link in ["right_thumb_DP", "right_index_DP"]
    })
else:
    print("No motion: opening would reduce table clearance too far.")

thumb = np.asarray(obs["bodies"]["right_thumb_DP"])
index = np.asarray(obs["bodies"]["right_index_DP"])
pose = kin.fk(obs["joint_pos"], "right_hand_C_MC")

print(json.dumps({
    "sim_time": obs["sim_time"],
    "cube": obs["perceived_objects"].get("orange_cube"),
    "pinch_reference": np.asarray(hand_point(obs, "right")).tolist(),
    "fingertip_midpoint": ((thumb + index) / 2).tolist(),
    "thumb_to_index": (index - thumb).tolist(),
    "tip_separation_m": float(np.linalg.norm(index - thumb)),
    "hand_rotation": pose[:3, :3].tolist(),
    "right_bodies": {
        k: np.asarray(v).tolist()
        for k, v in obs["bodies"].items() if k.startswith("right_")
    },
    "right_arm_and_hand_joints": {
        k: float(obs["joint_pos"][k])
        for k in list(ARM_JOINTS["right"]) + [
            name for names in HAND_JOINTS["right"].values()
            for name in names
        ]
    },
}))
```