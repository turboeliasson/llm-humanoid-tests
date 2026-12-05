from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's check all links of thumb and index (PP, MP, DP, tips) in world frame at grasp target
# for different wrist orientations or hand orientations!
q_grasp, err = kin.ik_position(q0, "right_hand_C_MC", cube_xyz, ARM_JOINTS["right"], PALM_POINT["right"])
q_test = dict(q0)
q_test.update(q_grasp)

def print_hand_geometry(q, label):
    print(f"\n--- {label} ---")
    hp = kin.position(q, "right_hand_C_MC", PALM_POINT["right"])
    print(f"hand_point: {np.round(hp, 4)} (diff from cube: {np.round(hp - cube_xyz, 4)})")
    for link in ["right_hand_C_MC", "right_thumb_MC", "right_thumb_PP", "right_thumb_DP",
                 "right_index_PP", "right_index_MP", "right_index_DP",
                 "right_middle_PP", "right_middle_MP", "right_middle_DP",
                 "right_ring_PP", "right_ring_MP", "right_ring_DP",
                 "right_pinky_PP", "right_pinky_MP", "right_pinky_DP"]:
        p = kin.position(q, link)
        # also tip (+0.025 along x) if DP
        if link.endswith("_DP"):
            p_tip = kin.position(q, link, (0.025, 0.0, 0.0))
            print(f"  {link:18s}: base={np.round(p, 4)} (z_rel_table={p[2]-1.035:+.4f}), tip={np.round(p_tip, 4)} (z_rel_table={p_tip[2]-1.035:+.4f})")
        else:
            print(f"  {link:18s}: base={np.round(p, 4)} (z_rel_table={p[2]-1.035:+.4f})")

print_hand_geometry(q_test, "Default ik_position at cube with q0 fingers")

q_test_closed = dict(q_test)
q_test_closed.update({
    "right_thumb_CMC_FE": 1.87,
    "right_thumb_CMC_AA": 0.27,
    "right_thumb_MCP_FE": -0.49,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.55,
    "right_index_DIP": 0.03,
})
print_hand_geometry(q_test_closed, "Default ik_position at cube with demo closed fingers")

