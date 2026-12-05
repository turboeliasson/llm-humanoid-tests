I will optimize the right wrist orientation so the tucked middle, ring, and pinky fingers stay well above the table while the open thumb and index jaws remain level around the pinch point, then align at hover height to calibrate the arm tracking offset before descending to straddle the cube.

```python
obs = robot.observe()
q_cur = dict(obs["joint_pos"])

# Average all perceived cube positions so far to reduce 5mm vision noise
cube_obs_now = np.array(obs["perceived_objects"]["orange_cube"]["position"])
cube_history = np.array([
    [-0.0579, -0.1448, 1.0594],
    [-0.0532, -0.1533, 1.0618],
    [-0.0646, -0.1523, 1.0612],
    [-0.0625, -0.1484, 1.0588],
    [-0.0710, -0.1497, 1.0635],
    cube_obs_now
])
cube_xy = np.mean(cube_history[:, :2], axis=0)
# Table is at 1.035 and cube is 0.05m, so true cube center z is 1.060
cube_pos = np.array([cube_xy[0], cube_xy[1], 1.060])
print("Current cube obs:", np.round(cube_obs_now, 4), "Filtered cube_pos:", np.round(cube_pos, 4))

# Define open pre-grasp finger posture centered around PALM_POINT
q_open_fingers = {
    "right_thumb_CMC_FE": 1.65,
    "right_thumb_CMC_AA": 0.25,
    "right_thumb_MCP_FE": -0.52,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.40,
    "right_index_MCP_AA": 0.28,
    "right_index_PIP": 0.40,
    "right_index_DIP": 0.03,
}
for f in ["middle", "ring", "pinky"]:
    q_open_fingers[f"right_{f}_MCP_FE"] = 1.45
    q_open_fingers[f"right_{f}_PIP"] = 1.60
    q_open_fingers[f"right_{f}_DIP"] = 1.25

q_base = dict(q_cur)
q_base.update(q_open_fingers)
T_hand_inv = np.linalg.inv(kin.fk(q_base, "right_hand_C_MC"))
p_th_local = (T_hand_inv @ np.append(kin.position(q_base, "right_thumb_DP"), 1.0))[:3]
p_in_local = (T_hand_inv @ np.append(kin.position(q_base, "right_index_DP"), 1.0))[:3]
palm_local = np.array(PALM_POINT["right"])
# Use a grasp center point between DP midpoint and PALM_POINT so fingertip pads center on the cube
grasp_offset_local = 0.4 * (0.5 * (p_th_local + p_in_local)) + 0.6 * palm_local
print("p_th_local:", np.round(p_th_local, 4), "p_in_local:", np.round(p_in_local, 4))
print("grasp_offset_local:", np.round(grasp_offset_local, 4), "open gap:", round(float(np.linalg.norm(p_th_local - p_in_local)), 4))

upper_arm_joints = ARM_JOINTS["right"][:4]
best_score = -1e9
best_q_grasp = None
best_info = None

for w_roll in np.linspace(-1.8, 1.4, 17):
    for w_pitch in np.linspace(-0.55, 0.55, 7):
        for w_yaw in np.linspace(-1.1, 0.6, 9):
            q_cand = dict(q_base)
            q_cand["right_wrist_roll_joint"] = float(w_roll)
            q_cand["right_wrist_pitch_joint"] = float(w_pitch)
            q_cand["right_wrist_yaw_joint"] = float(w_yaw)
            q_ik, err = kin.ik_position(
                q_cand, "right_hand_C_MC", cube_pos,
                upper_arm_joints, offset=tuple(grasp_offset_local)
            )
            if err > 0.004:
                continue
            q_full = dict(q_cand)
            q_full.update(q_ik)
            p_th = kin.position(q_full, "right_thumb_DP")
            p_in = kin.position(q_full, "right_index_DP")
            p_palm = kin.position(q_full, "right_hand_C_MC", PALM_POINT["right"])
            p_mid = kin.position(q_full, "right_middle_DP")
            p_rng = kin.position(q_full, "right_ring_DP")
            p_pnk = kin.position(q_full, "right_pinky_DP")
            p_cmc = kin.position(q_full, "right_hand_C_MC")
            p_wrs = kin.position(q_full, "right_wrist_yaw_link")

            min_other_z = min(p_mid[2], p_rng[2], p_pnk[2], p_cmc[2], p_wrs[2])
            min_pinch_z = min(p_th[2], p_in[2], p_palm[2])
            if min_other_z < 1.070 or min_pinch_z < 1.052:
                continue
            z_diff = abs(p_th[2] - p_in[2])
            palm_z_diff = abs(p_palm[2] - 1.060)
            joint_move = sum((q_full[j] - q_cur[j])**2 for j in ARM_JOINTS["right"])
            score = (min_other_z - 1.035) * 3.0 - z_diff * 6.0 - palm_z_diff * 4.0 - 0.08 * joint_move
            if score > best_score:
                best_score = score
                best_q_grasp = q_full
                best_info = (w_roll, w_pitch, w_yaw, err, p_th, p_in, p_palm, min_other_z)

print("Selected wrist (roll, pitch, yaw):", np.round(best_info[:3], 3), "IK err:", round(best_info[3], 5))
print("Predicted at grasp -> thumb_DP:", np.round(best_info[4], 4), "index_DP:", np.round(best_info[5], 4))
print("Predicted PALM_POINT:", np.round(best_info[6], 4), "min_other_z:", round(best_info[7], 4))

# Step 1: Move to aligned hover (6 cm above cube) and measure actual tracking offset
hover_target = cube_pos + np.array([0.0, 0.0, 0.06])
q_hover_ik, hover_err = kin.ik_position(
    best_q_grasp, "right_hand_C_MC", hover_target,
    upper_arm_joints, offset=tuple(grasp_offset_local)
)
q_hover = dict(best_q_grasp)
q_hover.update(q_hover_ik)

cmd_hover = {j: q_hover[j] for j in ARM_JOINTS["right"]}
cmd_hover.update(q_open_fingers)
for j in WAIST_JOINTS:
    cmd_hover[j] = q_cur[j]

obs = robot.move_joints(cmd_hover, duration=1.2)
q_after_hover = dict(obs["joint_pos"])
actual_hover_pt = kin.position(q_after_hover, "right_hand_C_MC", tuple(grasp_offset_local))
tracking_err = actual_hover_pt - hover_target
print("Hover actual_pt:", np.round(actual_hover_pt, 4), "tracking_err:", np.round(tracking_err, 4))

# Step 2: Compensate tracking offset and descend straight down to pre-grasp straddling the cube
corrected_grasp_target = cube_pos - np.clip(tracking_err, -0.015, 0.015)
q_desc_ik, desc_err = kin.ik_position(
    best_q_grasp, "right_hand_C_MC", corrected_grasp_target,
    upper_arm_joints, offset=tuple(grasp_offset_local)
)
q_desc = dict(best_q_grasp)
q_desc.update(q_desc_ik)

cmd_desc = {j: q_desc[j] for j in ARM_JOINTS["right"]}
cmd_desc.update(q_open_fingers)
for j in WAIST_JOINTS:
    cmd_desc[j] = q_cur[j]

obs = robot.move_joints(cmd_desc, duration=1.2)
q_now = dict(obs["joint_pos"])
p_th_now = np.array(obs["bodies"]["right_thumb_DP"])
p_in_now = np.array(obs["bodies"]["right_index_DP"])
p_palm_now = hand_point(obs, "right")
p_grasp_now = kin.position(q_now, "right_hand_C_MC", tuple(grasp_offset_local))

print("After descent to pre-grasp:")
print("  thumb_DP:", np.round(p_th_now, 4))
print("  index_DP:", np.round(p_in_now, 4))
print("  DP midpoint:", np.round(0.5 * (p_th_now + p_in_now), 4))
print("  hand_point (PALM_POINT):", np.round(p_palm_now, 4))
print("  grasp_offset point:", np.round(p_grasp_now, 4))
print("  min other finger z:", round(min(obs["bodies"][f"right_{f}_DP"][2] for f in ["middle", "ring", "pinky"]), 4))
print("  perceived cube:", obs["perceived_objects"]["orange_cube"]["position"])
```