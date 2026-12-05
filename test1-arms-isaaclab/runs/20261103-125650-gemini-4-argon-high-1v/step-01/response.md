I will inspect the kinematic model, joint limits, and hand frame geometry while moving the right arm to a safe elevated staging pose near the table edge.

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_pos = np.array(obs["perceived_objects"]["orange_cube"]["position"])

print("PALM_POINT right:", PALM_POINT["right"])
print("Initial hand_point right:", np.round(hand_point(obs, "right"), 4))
print("Cube pos:", np.round(cube_pos, 4))

T_hand = kin.fk(q0, "right_hand_C_MC")
print("T_hand initial:\n", np.round(T_hand, 4))

for fname in ["thumb", "index", "middle", "ring", "pinky"]:
    link = f"right_{fname}_DP"
    p_world = kin.position(q0, link)
    p_local = np.linalg.inv(T_hand) @ np.append(p_world, 1.0)
    print(f"{link} world: {np.round(p_world, 4)}, local: {np.round(p_local[:3], 4)}")

print("Arm & waist limits:")
for j in WAIST_JOINTS + ARM_JOINTS["right"]:
    print(f"  {j}: {np.round(kin.limits[j], 4)} (cur={q0[j]:.4f})")

print("Thumb & index limits:")
for f in ["thumb", "index", "middle", "ring", "pinky"]:
    print(f"  {f}:", {j: (round(kin.limits[j][0], 3), round(kin.limits[j][1], 3), round(q0[j], 3)) for j in HAND_JOINTS["right"][f]})

# Move right hand to a safe elevated staging position before the cube
target_stage = np.array([-0.18, -0.16, 1.20])
q_stage, err = kin.ik_position(
    q0, "right_hand_C_MC", target_stage,
    ARM_JOINTS["right"], offset=PALM_POINT["right"]
)
print("Stage IK err:", err)
for fname in ["hand_C_MC", "thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP"]:
    print(f"Stage right_{fname}:", np.round(kin.position(q_stage, f"right_{fname}"), 4))

arm_targets = {j: q_stage[j] for j in ARM_JOINTS["right"]}
obs = robot.move_joints(arm_targets, duration=1.5)
print("After stage move hand_point:", np.round(hand_point(obs, "right"), 4))
print("Perceived cube:", obs["perceived_objects"]["orange_cube"])
```