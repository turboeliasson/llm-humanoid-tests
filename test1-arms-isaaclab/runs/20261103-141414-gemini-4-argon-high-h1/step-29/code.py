from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's inspect the exact world geometry of thumb_PP, thumb_DP (base, mid, tip), index_PP, index_MP, index_DP (base, mid, tip)
# in OPEN and CLOSED configurations for:
# Case A: wr=-1.10, wp=-0.10, wy=+0.05 (X-aligned front-back pinch)
# Case B: wr=-0.55, wp=+0.20, wy=-0.35 (Diagonal pinch)
# Case C: wr=-0.25, wp=+0.35, wy=-0.75 (Y-aligned left-right pinch)

q_open_fingers = {
    "right_thumb_CMC_FE": 1.65,
    "right_thumb_CMC_AA": -0.15,
    "right_thumb_MCP_FE": -0.50,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.45,
    "right_index_MCP_AA": 0.15,
    "right_index_PIP": 0.35,
    "right_index_DIP": 0.0,
}

q_closed_fingers = {
    "right_thumb_CMC_FE": 1.87,
    "right_thumb_CMC_AA": 0.27,
    "right_thumb_MCP_FE": -0.49,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.55,
    "right_index_DIP": 0.03,
}

for label, (wr, wp, wy) in [("Case A (X-pinch)", (-1.10, -0.10, 0.05)),
                            ("Case B (Diag-pinch)", (-0.55, 0.20, -0.35)),
                            ("Case C (Y-pinch)", (-0.25, 0.35, -0.75))]:
    q_g = dict(q0)
    q_g["right_wrist_roll_joint"] = wr
    q_g["right_wrist_pitch_joint"] = wp
    q_g["right_wrist_yaw_joint"] = wy
    for _ in range(5):
        sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
        q_g.update(sol)
    print(f"\n================ {label}: wr={wr}, wp={wp}, wy={wy} (err={err*1000:.2f}mm) ================")
    for mode, f_dict in [("OPEN", q_open_fingers), ("CLOSED", q_closed_fingers)]:
        q_m = dict(q_g)
        q_m.update(f_dict)
        th_b = kin.position(q_m, "right_thumb_DP", (0,0,0)) - cube_xyz
        th_m = kin.position(q_m, "right_thumb_DP", (0.015,0,0)) - cube_xyz
        th_t = kin.position(q_m, "right_thumb_DP", (0.028,0,0)) - cube_xyz
        in_b = kin.position(q_m, "right_index_DP", (0,0,0)) - cube_xyz
        in_m = kin.position(q_m, "right_index_DP", (0.015,0,0)) - cube_xyz
        in_t = kin.position(q_m, "right_index_DP", (0.028,0,0)) - cube_xyz
        print(f"  [{mode}] rel to cube_xyz:")
        print(f"    thumb_DP: base={np.round(th_b,4)}, mid={np.round(th_m,4)}, tip={np.round(th_t,4)}")
        print(f"    index_DP: base={np.round(in_b,4)}, mid={np.round(in_m,4)}, tip={np.round(in_t,4)}")
        print(f"    gap (in_mid - th_mid): {np.round(in_m - th_m, 4)} (norm={np.linalg.norm(in_m - th_m)*100:.2f}cm)")

