from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

wr, wp, wy = -1.00, -0.08, -0.05
q_g = dict(q0)
q_g["right_wrist_roll_joint"] = wr
q_g["right_wrist_pitch_joint"] = wp
q_g["right_wrist_yaw_joint"] = wy
for _ in range(6):
    sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
    q_g.update(sol)

# Let's check thumb & index joints in OPEN, CLOSED, and SQUEEZE at (wr=-1.00, wp=-0.08, wy=-0.05)
# We want:
# - In OPEN: thumb_DP at dx ~ -0.045, dy ~ 0, dz >= -0.010; index_DP at dx ~ +0.045, dy ~ 0, dz >= -0.005
# - In CLOSED: thumb_DP mid at dx ~ -0.010, dy ~ 0, dz ~ 0; index_DP mid at dx ~ +0.008, dy ~ 0, dz ~ 0
# - In SQUEEZE: thumb_DP mid at dx ~ -0.005, dy ~ 0, dz ~ 0; index_DP mid at dx ~ +0.003, dy ~ 0, dz ~ 0

configs = {
    "OPEN": {
        "right_thumb_CMC_FE": 1.82, "right_thumb_CMC_AA": -0.08, "right_thumb_MCP_FE": -0.45, "right_thumb_MCP_AA": -0.10, "right_thumb_IP": 0.0,
        "right_index_MCP_FE": 0.55, "right_index_MCP_AA": 0.25, "right_index_PIP": 0.35, "right_index_DIP": 0.0,
    },
    "CLOSED": {
        "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
        "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03,
    },
    "SQUEEZE": {
        "right_thumb_CMC_FE": 1.89, "right_thumb_CMC_AA": 0.32, "right_thumb_MCP_FE": -0.35, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.10,
        "right_index_MCP_FE": 1.05, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.62, "right_index_DIP": 0.10,
    }
}

for name, fcfg in configs.items():
    q_m = dict(q_g)
    q_m.update(fcfg)
    th_b = kin.position(q_m, "right_thumb_DP", (0,0,0)) - cube_xyz
    th_m = kin.position(q_m, "right_thumb_DP", (0.015,0,0)) - cube_xyz
    th_t = kin.position(q_m, "right_thumb_DP", (0.028,0,0)) - cube_xyz
    in_b = kin.position(q_m, "right_index_DP", (0,0,0)) - cube_xyz
    in_m = kin.position(q_m, "right_index_DP", (0.015,0,0)) - cube_xyz
    in_t = kin.position(q_m, "right_index_DP", (0.028,0,0)) - cube_xyz
    print(f"\n[{name}]")
    print(f"  thumb_DP rel: base={np.round(th_b,4)}, mid={np.round(th_m,4)}, tip={np.round(th_t,4)}")
    print(f"  index_DP rel: base={np.round(in_b,4)}, mid={np.round(in_m,4)}, tip={np.round(in_t,4)}")
    print(f"  midpt={(np.round(0.5*(th_m+in_m), 4))}, gap={(np.round(in_m - th_m, 4))} (norm={np.linalg.norm(in_m-th_m)*100:.2f}cm)")

