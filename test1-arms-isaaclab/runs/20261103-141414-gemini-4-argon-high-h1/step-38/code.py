from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

# Average cube and hand_point before final 2.8cm descent
cb_list, hp_list = [], []
for _ in range(5):
    o = robot.observe()
    cb_list.append(o["perceived_objects"]["orange_cube"]["position"])
    hp_list.append(hand_point(o, "right"))
obs = o
q_cur = dict(obs["joint_pos"])
cube_xyz = np.mean(cb_list, axis=0)
hp_before = np.mean(hp_list, axis=0)
print("Before final descent - cube_xyz:", np.round(cube_xyz, 4), "hp:", np.round(hp_before, 4))

free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
wr, wp, wy = -0.90, -0.05, -0.05

OPEN_FINGERS = {
    "right_thumb_CMC_FE": 1.80, "right_thumb_CMC_AA": -0.15, "right_thumb_MCP_FE": -0.45, "right_thumb_MCP_AA": 0.25, "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.50, "right_index_MCP_AA": 0.25, "right_index_PIP": 0.35, "right_index_DIP": 0.0,
    "right_middle_MCP_FE": 0.0, "right_middle_MCP_AA": 0.20, "right_middle_PIP": 0.25, "right_middle_DIP": 0.20,
    "right_ring_MCP_FE": 0.0, "right_ring_MCP_AA": 0.20, "right_ring_PIP": 0.25, "right_ring_DIP": 0.20,
    "right_pinky_CMC": 0.05, "right_pinky_MCP_FE": 0.0, "right_pinky_MCP_AA": 0.20, "right_pinky_PIP": 0.25, "right_pinky_DIP": 0.20,
}

CLOSED_FINGERS = dict(OPEN_FINGERS)
CLOSED_FINGERS.update({
    "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03,
})

SQUEEZE_FINGERS = dict(OPEN_FINGERS)
SQUEEZE_FINGERS.update({
    "right_thumb_CMC_FE": 1.89, "right_thumb_CMC_AA": 0.33, "right_thumb_MCP_FE": -0.35, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.08,
    "right_index_MCP_FE": 1.05, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.62, "right_index_DIP": 0.08,
})

def solve_arm_full(q_seed_full, target_xyz):
    q = dict(q_seed_full)
    q["right_wrist_roll_joint"] = wr
    q["right_wrist_pitch_joint"] = wp
    q["right_wrist_yaw_joint"] = wy
    for _ in range(8):
        sol, err = kin.ik_position(q, "right_hand_C_MC", target_xyz, free_4, PALM_POINT["right"])
        q.update(sol)
    return q, err

# Measured droop from earlier was [-0.0031, -0.0008, -0.0056]
droop = np.array([-0.0031, -0.0008, -0.0056])
desired_grasp = cube_xyz + np.array([0.001, 0.0, 0.001])
cmd_grasp_target = desired_grasp - droop

q_grasp_full, err_g = solve_arm_full(q_cur, cmd_grasp_target)
cmd_grasp = {j: q_grasp_full[j] for j in ARM_JOINTS["right"]}
cmd_grasp.update(OPEN_FINGERS)

# 1. Descend to grasp height
obs = robot.move_joints(
    cmd_grasp,
    duration=1.5,
    intent="lower the open right hand the remaining 2.8 cm to place the pinch point at the cube center height",
    expect="the open hand lowers smoothly around the cube; fingertips stay above the table; cube stays near its position within vision noise",
    watch=True
)
print("1. Grasp descent watchdog:", obs.get("watchdog"))

hp_at_grasp = hand_point(obs, "right")
cb_at_grasp = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("At grasp - hp:", np.round(hp_at_grasp, 4), "cube:", np.round(cb_at_grasp, 4), "diff:", np.round(hp_at_grasp - cb_at_grasp, 4))

if not obs.get("watchdog", {}).get("stopped", False):
    # 2. Close fingers onto the cube
    cmd_close = {j: q_grasp_full[j] for j in ARM_JOINTS["right"]}
    cmd_close.update(CLOSED_FINGERS)
    obs = robot.move_joints(
        cmd_close,
        duration=1.0,
        intent="close the right thumb and index finger to pinch the sides of the orange cube at its center",
        expect="thumb and index pads close onto opposite sides of the cube; cube stays at the pinch point",
        watch=True
    )
    print("2. Close fingers watchdog:", obs.get("watchdog"))

    # 3. Add extra squeeze
    cmd_squeeze = {j: q_grasp_full[j] for j in ARM_JOINTS["right"]}
    cmd_squeeze.update(SQUEEZE_FINGERS)
    obs = robot.move_joints(
        cmd_squeeze,
        duration=0.8,
        intent="apply extra squeeze with thumb and index finger to secure the grip on the cube",
        expect="fingers maintain firm contact on the cube; cube stays in the grip",
        watch=True
    )
    print("3. Squeeze watchdog:", obs.get("watchdog"))

    # Record pre-lift averaged positions
    hp_pre_list, cb_pre_list = [], []
    for _ in range(5):
        o = robot.observe()
        hp_pre_list.append(hand_point(o, "right"))
        cb_pre_list.append(o["perceived_objects"]["orange_cube"]["position"])
    hp_pre = np.mean(hp_pre_list, axis=0)
    cb_pre = np.mean(cb_pre_list, axis=0)
    print("Pre-lift averaged - hp:", np.round(hp_pre, 4), "cube:", np.round(cb_pre, 4))

    # 4. Lift 2.5 cm to check grip
    cmd_check_target = cmd_grasp_target + np.array([0.0, 0.0, 0.025])
    q_check_full, err_c = solve_arm_full(q_grasp_full, cmd_check_target)
    cmd_check = {j: q_check_full[j] for j in ARM_JOINTS["right"]}
    cmd_check.update(SQUEEZE_FINGERS)
    obs = robot.move_joints(
        cmd_check,
        duration=1.2,
        intent="lift the right hand 2.5 cm to verify the cube rises with the hand",
        expect="the hand and the grasped orange cube both rise by about 2 to 2.5 cm above the table",
        watch=True
    )
    print("4. Check lift watchdog:", obs.get("watchdog"))

    hp_post_list, cb_post_list = [], []
    for _ in range(6):
        o = robot.observe()
        hp_post_list.append(hand_point(o, "right"))
        cb_post_list.append(o["perceived_objects"]["orange_cube"]["position"])
    hp_post = np.mean(hp_post_list, axis=0)
    cb_post = np.mean(cb_post_list, axis=0)
    print("Post-check-lift averaged - hp:", np.round(hp_post, 4), "cube:", np.round(cb_post, 4))
    print("Delta z - hand:", round((hp_post[2] - hp_pre[2])*1000, 1), "mm, cube:", round((cb_post[2] - cb_pre[2])*1000, 1), "mm")

