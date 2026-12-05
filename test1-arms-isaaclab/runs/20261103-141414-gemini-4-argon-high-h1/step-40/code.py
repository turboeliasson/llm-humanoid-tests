from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q_cur = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

for link in ["right_thumb_DP", "right_index_DP"]:
    b = kin.position(q_cur, link, (0,0,0))
    m = kin.position(q_cur, link, (0.015,0,0))
    t = kin.position(q_cur, link, (0.028,0,0))
    print(f"Actual {link:15s}: base={np.round(b,4)}, mid={np.round(m,4)}, tip={np.round(t,4)}")
print("Actual hand_point     :", np.round(hand_point(obs, "right"), 4))
print("Cube xyz              :", np.round(cube_xyz, 4))

# Let's check actual vs commanded finger angles:
for f in ["thumb", "index"]:
    print(f"Actual {f}:", {j.replace('right_',''): round(q_cur[j], 3) for j in HAND_JOINTS["right"][f]})

# Look at where the pads are: let's see if we should tighten squeeze slightly more and lift 3 cm to test the grip!
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
wr, wp, wy = -0.90, -0.05, -0.05

def solve_arm_full(q_seed_full, target_xyz):
    q = dict(q_seed_full)
    q["right_wrist_roll_joint"] = wr
    q["right_wrist_pitch_joint"] = wp
    q["right_wrist_yaw_joint"] = wy
    for _ in range(8):
        sol, err = kin.ik_position(q, "right_hand_C_MC", target_xyz, free_4, PALM_POINT["right"])
        q.update(sol)
    return q, err

SQUEEZE_FINGERS = {
    "right_thumb_CMC_FE": 1.90, "right_thumb_CMC_AA": 0.34, "right_thumb_MCP_FE": -0.30, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.12,
    "right_index_MCP_FE": 1.10, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.65, "right_index_DIP": 0.12,
    "right_middle_MCP_FE": 0.0, "right_middle_MCP_AA": 0.20, "right_middle_PIP": 0.25, "right_middle_DIP": 0.20,
    "right_ring_MCP_FE": 0.0, "right_ring_MCP_AA": 0.20, "right_ring_PIP": 0.25, "right_ring_DIP": 0.20,
    "right_pinky_CMC": 0.05, "right_pinky_MCP_FE": 0.0, "right_pinky_MCP_AA": 0.20, "right_pinky_PIP": 0.25, "right_pinky_DIP": 0.20,
}

# Average pre-lift state
hp_pre_list, cb_pre_list = [], []
for _ in range(5):
    o = robot.observe()
    hp_pre_list.append(hand_point(o, "right"))
    cb_pre_list.append(o["perceived_objects"]["orange_cube"]["position"])
hp_pre = np.mean(hp_pre_list, axis=0)
cb_pre = np.mean(cb_pre_list, axis=0)

# Solve for a 3 cm test lift from current model hand_point
cur_model_hp = kin.position(q_cur, "right_hand_C_MC", PALM_POINT["right"])
cmd_check_target = cur_model_hp + np.array([0.0, 0.0, 0.030])
q_check_full, err_c = solve_arm_full(q_cur, cmd_check_target)
cmd_check = {j: q_check_full[j] for j in ARM_JOINTS["right"]}
cmd_check.update(SQUEEZE_FINGERS)

obs = robot.move_joints(
    cmd_check,
    duration=1.5,
    intent="test-lift the grasped orange cube by 3 cm",
    expect="the hand and cube start nearly still and gradually rise up to 3 cm; up to 10 mm vision noise on cube position is normal throughout the move",
    watch=True
)
print("Check lift watchdog:", obs.get("watchdog"))

hp_post_list, cb_post_list = [], []
for _ in range(6):
    o = robot.observe()
    hp_post_list.append(hand_point(o, "right"))
    cb_post_list.append(o["perceived_objects"]["orange_cube"]["position"])
hp_post = np.mean(hp_post_list, axis=0)
cb_post = np.mean(cb_post_list, axis=0)
print("Pre-lift  - hp:", np.round(hp_pre, 4), "cube:", np.round(cb_pre, 4))
print("Post-lift - hp:", np.round(hp_post, 4), "cube:", np.round(cb_post, 4))
print(f"Delta z: hand={1000*(hp_post[2]-hp_pre[2]):.1f}mm, cube={1000*(cb_post[2]-cb_pre[2]):.1f}mm")

