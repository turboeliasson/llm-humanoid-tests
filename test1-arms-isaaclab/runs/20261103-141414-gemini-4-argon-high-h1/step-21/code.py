from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)

q_nv_open = dict(q0)
q_nv_closed = dict(q0)
q_nv_closed.update({
    "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03,
})

# Let's check the distance between EVERY point on the thumb (PP, DP) and EVERY point on the index (PP, MP, DP) in q_nv_open and q_nv_closed!
for s_th in [0.0, 0.015, 0.030]:
    for s_in in [0.0, 0.015, 0.030]:
        p_th_o = (T_inv0 @ np.append(kin.position(q_nv_open, "right_thumb_DP", (s_th, 0, 0)), 1.0))[:3]
        p_in_o = (T_inv0 @ np.append(kin.position(q_nv_open, "right_index_DP", (s_in, 0, 0)), 1.0))[:3]
        p_th_c = (T_inv0 @ np.append(kin.position(q_nv_closed, "right_thumb_DP", (s_th, 0, 0)), 1.0))[:3]
        p_in_c = (T_inv0 @ np.append(kin.position(q_nv_closed, "right_index_DP", (s_in, 0, 0)), 1.0))[:3]
        d_o = np.linalg.norm(p_in_o - p_th_o)
        d_c = np.linalg.norm(p_in_c - p_th_c)
        if s_th == s_in:
            print(f"offset={s_th:.3f}: open_dist={d_o*100:.2f}cm (diff={np.round(p_in_o-p_th_o,4)}), closed_dist={d_c*100:.2f}cm (diff={np.round(p_in_c-p_th_c,4)}), midpoint_open={np.round(0.5*(p_in_o+p_th_o),4)}")

# Also check PP and MP!
p_th_pp_o = (T_inv0 @ np.append(kin.position(q_nv_open, "right_thumb_PP", (0.02, 0, 0)), 1.0))[:3]
p_in_mp_o = (T_inv0 @ np.append(kin.position(q_nv_open, "right_index_MP", (0.015, 0, 0)), 1.0))[:3]
print(f"PP(0.02) vs MP(0.015): open_dist={np.linalg.norm(p_in_mp_o - p_th_pp_o)*100:.2f}cm, diff={np.round(p_in_mp_o - p_th_pp_o, 4)}")

