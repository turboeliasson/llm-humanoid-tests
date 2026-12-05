from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's check what happens if we use all 7 arm joints to place:
# 1) PALM_POINT at cube_xyz: [-0.062, -0.151, 1.0606]
# 2) How are thumb_DP and index_DP oriented relative to the cube in different arm configurations?
# Wait: how is the cube oriented, and how do thumb and index pinch it?
# Let's check the vector (p_index_tip - p_thumb_tip) and (p_index_DP - p_thumb_DP) in the hand frame!

T_hand = kin.fk(q0, "right_hand_C_MC")
T_inv = np.linalg.inv(T_hand)

for name, offset in [("thumb_DP_base", (0,0,0)), ("thumb_DP_mid", (0.015,0,0)), ("thumb_DP_tip", (0.028,0,0))]:
    p = (T_inv @ np.append(kin.position(q0, "right_thumb_DP", offset), 1.0))[:3]
    print(f"q0 {name:15s}: local={np.round(p, 4)}")

for name, offset in [("index_DP_base", (0,0,0)), ("index_DP_mid", (0.015,0,0)), ("index_DP_tip", (0.028,0,0))]:
    p = (T_inv @ np.append(kin.position(q0, "right_index_DP", offset), 1.0))[:3]
    print(f"q0 {name:15s}: local={np.round(p, 4)}")

print("PALM_POINT local :", np.round(PALM_POINT["right"], 4))

