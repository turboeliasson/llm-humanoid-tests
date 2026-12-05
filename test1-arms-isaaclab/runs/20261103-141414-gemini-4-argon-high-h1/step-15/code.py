from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's check: in q0, what are the positions of thumb_DP, index_DP, middle_DP, ring_DP, pinky_DP
# relative to PALM_POINT in the local hand frame?
T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)
pp_loc = np.array(PALM_POINT["right"])

print("Offsets from PALM_POINT in local frame of right_hand_C_MC (at q0 finger angles):")
for link in ["right_hand_C_MC", "right_thumb_PP", "right_thumb_DP", "right_index_PP", "right_index_MP", "right_index_DP",
             "right_middle_PP", "right_middle_MP", "right_middle_DP", "right_ring_MP", "right_ring_DP", "right_pinky_MP", "right_pinky_DP"]:
    p_loc = (T_inv0 @ np.append(kin.position(q0, link), 1.0))[:3]
    diff = p_loc - pp_loc
    print(f"  {link:18s}: loc={np.round(p_loc, 4)}, rel_to_PALM_POINT={np.round(diff, 4)}")

# What if middle, ring, pinky are STRAIGHT (all 0) vs CURLED (MCP_FE=1.4, PIP=1.5, DIP=1.2)?
q_straight_mrp = dict(q0)
for f in ["middle", "ring", "pinky"]:
    for j in HAND_JOINTS["right"][f]:
        q_straight_mrp[j] = 0.0

q_curled_mrp = dict(q0)
for f in ["middle", "ring", "pinky"]:
    for j in HAND_JOINTS["right"][f]:
        if "MCP_FE" in j or "PIP" in j or "DIP" in j:
            q_curled_mrp[j] = 1.4

print("\nIf middle/ring/pinky are STRAIGHT (0.0):")
for link in ["right_middle_MP", "right_middle_DP", "right_ring_MP", "right_ring_DP", "right_pinky_MP", "right_pinky_DP"]:
    p_loc = (T_inv0 @ np.append(kin.position(q_straight_mrp, link), 1.0))[:3]
    print(f"  {link:18s}: loc={np.round(p_loc, 4)}, rel_to_PALM_POINT={np.round(p_loc - pp_loc, 4)}")

print("\nIf middle/ring/pinky are FULLY CURLED (1.4):")
for link in ["right_middle_MP", "right_middle_DP", "right_ring_MP", "right_ring_DP", "right_pinky_MP", "right_pinky_DP"]:
    p_loc = (T_inv0 @ np.append(kin.position(q_curled_mrp, link), 1.0))[:3]
    print(f"  {link:18s}: loc={np.round(p_loc, 4)}, rel_to_PALM_POINT={np.round(p_loc - pp_loc, 4)}")

