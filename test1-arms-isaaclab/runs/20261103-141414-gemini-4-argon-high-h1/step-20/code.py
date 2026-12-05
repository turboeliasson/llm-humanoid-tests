from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's check in the LOCAL frame of right_hand_C_MC:
# How can we open the thumb and index wide (say 8-9 cm apart), and how do they close to pinch PALM_POINT?
T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)

def local_pt(q, link, off=(0,0,0)):
    return (T_inv0 @ np.append(kin.position(q, link, off), 1.0))[:3]

print("PALM_POINT local:", np.round(PALM_POINT["right"], 4))
# Let's test different thumb and index joint values in local frame!
for th_cmc_fe in [1.2, 1.5, 1.82, 1.90]:
    for th_cmc_aa in [-0.2, 0.0, 0.14, 0.30]:
        for th_mcp_fe in [-0.5, 0.0, 0.5]:
            q_t = dict(q0)
            q_t["right_thumb_CMC_FE"] = th_cmc_fe
            q_t["right_thumb_CMC_AA"] = th_cmc_aa
            q_t["right_thumb_MCP_FE"] = th_mcp_fe
            p_base = local_pt(q_t, "right_thumb_DP", (0,0,0))
            p_mid  = local_pt(q_t, "right_thumb_DP", (0.015,0,0))
            p_tip  = local_pt(q_t, "right_thumb_DP", (0.025,0,0))
            if abs(p_mid[0] - 0.086) < 0.025 and abs(p_mid[1] - 0.007) < 0.03:
                print(f"Thumb (cmc_fe={th_cmc_fe:.2f}, cmc_aa={th_cmc_aa:+.2f}, mcp_fe={th_mcp_fe:+.2f}): base={np.round(p_base,4)}, mid={np.round(p_mid,4)}, tip={np.round(p_tip,4)}")

print("")
for in_mcp_fe in [0.2, 0.5, 0.7, 0.95, 1.15]:
    for in_pip in [0.2, 0.4, 0.55, 0.8]:
        q_t = dict(q0)
        q_t["right_index_MCP_FE"] = in_mcp_fe
        q_t["right_index_PIP"] = in_pip
        p_base = local_pt(q_t, "right_index_DP", (0,0,0))
        p_mid  = local_pt(q_t, "right_index_DP", (0.015,0,0))
        p_tip  = local_pt(q_t, "right_index_DP", (0.025,0,0))
        if abs(p_mid[0] - 0.086) < 0.03:
            print(f"Index (mcp_fe={in_mcp_fe:.2f}, pip={in_pip:.2f}): base={np.round(p_base,4)}, mid={np.round(p_mid,4)}, tip={np.round(p_tip,4)}")

