from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("Initial cube_xyz:", np.round(cube_xyz, 4))

free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
wr, wp, wy = -1.00, -0.08, -0.05

def solve_arm(q_seed, target_xyz, wr_val=wr, wp_val=wp, wy_val=wy):
    q = dict(q_seed)
    q["right_wrist_roll_joint"] = wr_val
    q["right_wrist_pitch_joint"] = wp_val
    q["right_wrist_yaw_joint"] = wy_val
    for _ in range(8):
        sol, err = kin.ik_position(q, "right_hand_C_MC", target_xyz, free_4, PALM_POINT["right"])
        q.update(sol)
    p_actual = kin.position(q, "right_hand_C_MC", PALM_POINT["right"])
    err = np.linalg.norm(target_xyz - p_actual)
    return {j: q[j] for j in ARM_JOINTS["right"]}, err

# Define finger configurations
OPEN_FINGERS = {
    "right_thumb_CMC_FE": 1.65,
    "right_thumb_CMC_AA": -0.05,
    "right_thumb_MCP_FE": 0.05,
    "right_thumb_MCP_AA": -0.10,
    "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.50,
    "right_index_MCP_AA": 0.25,
    "right_index_PIP": 0.35,
    "right_index_DIP": 0.0,
    "right_middle_MCP_FE": 0.0, "right_middle_MCP_AA": 0.20, "right_middle_PIP": 0.25, "right_middle_DIP": 0.20,
    "right_ring_MCP_FE": 0.0, "right_ring_MCP_AA": 0.20, "right_ring_PIP": 0.25, "right_ring_DIP": 0.20,
    "right_pinky_CMC": 0.05, "right_pinky_MCP_FE": 0.0, "right_pinky_MCP_AA": 0.20, "right_pinky_PIP": 0.25, "right_pinky_DIP": 0.20,
}

# Check OPEN_FINGERS geometry at grasp
q_grasp_arm, err_g = solve_arm(q0, cube_xyz)
q_grasp_test = dict(q0); q_grasp_test.update(q_grasp_arm); q_grasp_test.update(OPEN_FINGERS)
th_b = kin.position(q_grasp_test, "right_thumb_DP", (0,0,0)) - cube_xyz
th_m = kin.position(q_grasp_test, "right_thumb_DP", (0.015,0,0)) - cube_xyz
th_t = kin.position(q_grasp_test, "right_thumb_DP", (0.028,0,0)) - cube_xyz
in_b = kin.position(q_grasp_test, "right_index_DP", (0,0,0)) - cube_xyz
in_m = kin.position(q_grasp_test, "right_index_DP", (0.015,0,0)) - cube_xyz
in_t = kin.position(q_grasp_test, "right_index_DP", (0.028,0,0)) - cube_xyz
print("OPEN_FINGERS at grasp rel to cube:")
print("  thumb_DP:", np.round(th_b,4), np.round(th_m,4), np.round(th_t,4))
print("  index_DP:", np.round(in_b,4), np.round(in_m,4), np.round(in_t,4))

# Solve all stages: hover (+0.08m), grasp (0.0m), check_lift (+0.025m), full_lift (+0.14m)
hover_target = cube_xyz + np.array([0.0, 0.0, 0.08])
grasp_target = cube_xyz + np.array([0.0, 0.0, 0.00])
check_target = cube_xyz + np.array([0.0, 0.0, 0.025])
lift_target  = cube_xyz + np.array([0.0, 0.0, 0.14])

q_hover_arm, err_h = solve_arm(q0, hover_target)
q_grasp_arm, err_g = solve_arm(q_hover_arm, grasp_target)
q_check_arm, err_c = solve_arm(q_grasp_arm, check_target)
q_lift_arm,  err_l = solve_arm(q_check_arm, lift_target)

for name, qa, er in [("hover", q_hover_arm, err_h), ("grasp", q_grasp_arm, err_g), ("check", q_check_arm, err_c), ("lift", q_lift_arm, err_l)]:
    margins = [min(qa[j] - kin.limits[j][0], kin.limits[j][1] - qa[j]) for j in ARM_JOINTS["right"]]
    print(f"Stage {name:6s}: err={er*1000:.2f}mm, min_margin={min(margins):.3f} rad")

# Check interpolation path from q0 to hover
q_hover_cmd = {}
q_hover_cmd.update(q_hover_arm)
q_hover_cmd.update(OPEN_FINGERS)

links_check = ["right_hand_C_MC", "right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]
min_path_z = 999.0
for alpha in np.linspace(0.0, 1.0, 11):
    q_interp = dict(q0)
    for k, v in q_hover_cmd.items():
        q_interp[k] = (1.0 - alpha) * q0[k] + alpha * v
    zs = [kin.position(q_interp, l)[2] for l in links_check]
    min_path_z = min(min_path_z, min(zs))
print(f"Min link z along interpolation from q0 to hover: {min_path_z:.4f} (table=1.035)")

# Move to hover!
obs = robot.move_joints(
    q_hover_cmd,
    duration=3.0,
    intent="move the open right hand to hover 8 cm above the orange cube",
    expect="the right hand moves smoothly to hover above the cube without touching the table or the cube; the cube stays still",
    watch=True
)
print("Watchdog:", obs.get("watchdog"))
actual_hp = hand_point(obs, "right")
cube_after = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("Commanded hover_target:", np.round(hover_target, 4))
print("Actual hand_point     :", np.round(actual_hp, 4))
print("Offset (actual - cmd) :", np.round(actual_hp - hover_target, 4))
print("Cube after hover      :", np.round(cube_after, 4))
print("Max tracking error rad:", obs["arm_tracking_error_max_rad"])

