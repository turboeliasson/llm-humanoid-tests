from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)

q_closed = dict(q0)
q_closed.update({
    "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03,
})

print("In hand local frame:")
for link in ["right_thumb_MC", "right_thumb_PP", "right_thumb_DP", "right_index_PP", "right_index_MP", "right_index_DP"]:
    p0 = (T_inv0 @ np.append(kin.position(q0, link), 1.0))[:3]
    pc = (T_inv0 @ np.append(kin.position(q_closed, link), 1.0))[:3]
    p0_tip = (T_inv0 @ np.append(kin.position(q0, link, (0.025, 0, 0)), 1.0))[:3]
    pc_tip = (T_inv0 @ np.append(kin.position(q_closed, link, (0.025, 0, 0)), 1.0))[:3]
    print(f"{link:16s}: open_base={np.round(p0,4)} open_25={np.round(p0_tip,4)} | closed_base={np.round(pc,4)} closed_25={np.round(pc_tip,4)}")

