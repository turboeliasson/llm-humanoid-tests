from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q_cur = dict(obs["joint_pos"])
cube_xyz = np.array([-0.0602, -0.1488, 1.0595])

free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
q_g = dict(q_cur)
for _ in range(8):
    sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
    q_g.update(sol)

print("Thumb positions at grasp_xyz = cube_xyz:")
for cmc_fe in [1.65, 1.75, 1.82]:
    for cmc_aa in [-0.25, -0.15, -0.05]:
        for mcp_fe in [-0.30, -0.15, 0.0]:
            q_t = dict(q_g)
            q_t["right_thumb_CMC_FE"] = cmc_fe
            q_t["right_thumb_CMC_AA"] = cmc_aa
            q_t["right_thumb_MCP_FE"] = mcp_fe
            q_t["right_thumb_MCP_AA"] = -0.10
            q_t["right_thumb_IP"] = 0.0
            dp_b = kin.position(q_t, "right_thumb_DP", (0,0,0)) - cube_xyz
            dp_m = kin.position(q_t, "right_thumb_DP", (0.015,0,0)) - cube_xyz
            dp_t = kin.position(q_t, "right_thumb_DP", (0.028,0,0)) - cube_xyz
            print(f"  cmc_fe={cmc_fe:.2f}, cmc_aa={cmc_aa:+.2f}, mcp_fe={mcp_fe:+.2f} -> base={np.round(dp_b,4)}, mid={np.round(dp_m,4)}, tip={np.round(dp_t,4)}")

