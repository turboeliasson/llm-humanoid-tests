from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Wait: can the thumb and index oppose each other along ANY axis other than z_local in the hand frame?
# Let's check what the vector v_pinch_local = p_index_pad - p_thumb_pad can be across ALL possible thumb & index joint angles!
T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)
def loc_pt(q, link, off=(0,0,0)):
    return (T_inv0 @ np.append(kin.position(q, link, off), 1.0))[:3]

# Let's sample thumb and index joints and see what directions (p_in - p_th) can have in local hand frame!
# Specifically, can p_in and p_th have the same z_local and differ by 5cm in y_local or x_local?
max_dy = 0
for cmc_fe in np.linspace(-0.17, 1.92, 8):
    for cmc_aa in np.linspace(-0.35, 0.35, 5):
        for mcp_fe in np.linspace(-0.52, 1.40, 5):
            q_t = dict(q0)
            q_t["right_thumb_CMC_FE"] = cmc_fe
            q_t["right_thumb_CMC_AA"] = cmc_aa
            q_t["right_thumb_MCP_FE"] = mcp_fe
            p_th = loc_pt(q_t, "right_thumb_DP", (0.015, 0, 0))
            # Check y_local range of thumb vs index!
            if p_th[1] > max_dy:
                max_dy = p_th[1]

print("Max y_local of thumb pad:", max_dy)
# And what is the min and max y_local of index pad?
in_ys = []
for mcp_aa in [-0.35, 0.0, 0.35]:
    for mcp_fe in [0.0, 0.5, 1.0, 1.5]:
        q_t = dict(q0)
        q_t["right_index_MCP_AA"] = mcp_aa
        q_t["right_index_MCP_FE"] = mcp_fe
        in_ys.append(loc_pt(q_t, "right_index_DP", (0.015, 0, 0))[1])
print("Index pad y_local range:", min(in_ys), "to", max(in_ys))

