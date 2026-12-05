from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

# Step 1: Observe and average cube position
cube_list = []
for _ in range(5):
    o = robot.observe()
    cube_list.append(o["perceived_objects"]["orange_cube"]["position"])
obs = o
q_cur = dict(obs["joint_pos"])
cube_xyz = np.mean(cube_list, axis=0)
print("Cube xyz before descent:", np.round(cube_xyz, 4))

free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
wr, wp, wy = -0.90, -0.05, -0.05

OPEN_FINGERS = {
    "right_thumb_CMC_FE": 1.80,
    "right_thumb_CMC_AA": -0.15,
    "right_thumb_MCP_FE": -0.45,
    "right_thumb_MCP_AA": 0.25,
    "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.50,
    "right_index_MCP_AA": 0.25,
    "right_index_PIP": 0.35,
    "right_index_DIP": 0.0,
    "right_middle_MCP_FE": 0.0, "right_middle_MCP_AA": 0.20, "right_middle_PIP": 0.25, "right_middle_DIP": 0.20,
    "right_ring_MCP_FE": 0.0, "right_ring_MCP_AA": 0.20, "right_ring_PIP": 0.25, "right_ring_DIP": 0.20,
    "right_pinky_CMC": 0.05, "right_pinky_MCP_FE": 0.0, "right_pinky_MCP_AA": 0.20, "right_pinky_PIP": 0.25, "right_pinky_DIP": 0.20,
}

def solve_arm_full(q_seed_full, target_xyz):
    q = dict(q_seed_full)
    q["right_wrist_roll_joint"] = wr
    q["right_wrist_pitch_joint"] = wp
    q["right_wrist_yaw_joint"] = wy
    for _ in range(8):
        sol, err = kin.ik_position(q, "right_hand_C_MC", target_xyz, free_4, PALM_POINT["right"])
        q.update(sol)
    return q, err

# First center hover at cube_xyz + [0.001, 0.0, 0.075] (plus initial droop estimate [+0.0017, +0.0006, +0.0093])
droop_est = np.array([-0.0017, -0.0006, -0.0093])
desired_hover = cube_xyz + np.array([0.001, 0.0, 0.070])
cmd_hover_target = desired_hover - droop_est
q_hover_full, err_h = solve_arm_full(q_cur, cmd_hover_target)
cmd_hover = {j: q_hover_full[j] for j in ARM_JOINTS["right"]}
cmd_hover.update(OPEN_FINGERS)

obs = robot.move_joints(
    cmd_hover,
    duration=1.2,
    intent="align open right hand directly above the orange cube and widen thumb clearance",
    expect="hand adjusts position slightly at hover height; cube does not move",
    watch=True
)
print("Hover align watchdog:", obs.get("watchdog"))
actual_hp_hover = hand_point(obs, "right")
measured_droop = actual_hp_hover - cmd_hover_target
print("Measured droop at aligned hover:", np.round(measured_droop, 4))

# Now compute exact grasp target compensated for measured_droop!
# We want actual hand_point at grasp to be at cube_xyz + [0.001, 0.0, 0.000]
desired_grasp = cube_xyz + np.array([0.001, 0.0, 0.000])
cmd_grasp_target = desired_grasp - measured_droop

# Also a mid-descent waypoint at z + 0.030 for straight-line descent
desired_mid = cube_xyz + np.array([0.001, 0.0, 0.030])
cmd_mid_target = desired_mid - measured_droop

q_mid_full, err_m = solve_arm_full(obs["joint_pos"], cmd_mid_target)
q_grasp_full, err_g = solve_arm_full(q_mid_full, cmd_grasp_target)
print(f"Mid IK err={err_m*1000:.2f}mm, Grasp IK err={err_g*1000:.2f}mm")

# Execute smooth 2-stage straight-down descent
cmd_mid = {j: q_mid_full[j] for j in ARM_JOINTS["right"]}
cmd_mid.update(OPEN_FINGERS)
obs = robot.move_joints(
    cmd_mid,
    duration=1.2,
    intent="descend halfway toward the cube with fingers wide open",
    expect="hand moves straight down toward the cube; no finger touches the cube or table",
    watch=True
)
print("Mid descent watchdog:", obs.get("watchdog"))

if not obs.get("watchdog", {}).get("stopped", False):
    cmd_grasp = {j: q_grasp_full[j] for j in ARM_JOINTS["right"]}
    cmd_grasp.update(OPEN_FINGERS)
    obs = robot.move_joints(
        cmd_grasp,
        duration=1.5,
        intent="descend open right hand to grasp height around the middle of the orange cube",
        expect="open thumb and index straddle the front and back of the cube without moving it; no finger touches the table",
        watch=True
    )
    print("Grasp descent watchdog:", obs.get("watchdog"))

# Observe state at grasp height
hp_list, cb_list = [], []
for _ in range(5):
    o = robot.observe()
    hp_list.append(hand_point(o, "right"))
    cb_list.append(o["perceived_objects"]["orange_cube"]["position"])
obs = o
hp_now = np.mean(hp_list, axis=0)
cb_now = np.mean(cb_list, axis=0)
print("Actual hand_point at grasp:", np.round(hp_now, 4))
print("Cube xyz at grasp         :", np.round(cb_now, 4))
print("Diff (hp - cube)          :", np.round(hp_now - cb_now, 4))
for b in ["right_hand_C_MC", "right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
    print(f"  {b:18s}: {np.round(obs['bodies'][b], 4)}")

