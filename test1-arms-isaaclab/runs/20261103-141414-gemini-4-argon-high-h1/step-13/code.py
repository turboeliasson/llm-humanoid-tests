from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's understand the hand local frame at q0:
# In local frame of right_hand_C_MC:
# thumb_DP_mid = [0.0979, 0.0145, 0.0963]
# index_DP_mid = [0.0826, 0.0054, 0.1243]
# middle_MP    = [0.008, -0.006, 0.145]
# ring_MP      = [-0.004, -0.024, 0.139]
# pinky_MP     = [-0.001, -0.042, 0.133]
# Wait: why are middle_MP, ring_MP, pinky_MP at z_local ~ 0.14?
# Because MCP_FE of middle, ring, pinky in q0 are 0.45, 0.10, 0.10!
# What if we search over arm joint configurations that reach cube_xyz (and hover_xyz, lift_xyz)
# to see what hand orientations R_hand are physically reachable by the 7-DOF right arm?

# Wait: at cube_xyz = [-0.062, -0.151, 1.0606], how much freedom does the 7-DOF arm have?
# A 7-DOF arm fixing 3D position (PALM_POINT = cube_xyz) has a 4-DOF nullspace (3 orientation DOFs + 1 elbow redundancy DOF)!
# Why didn't changing wrist_yaw alone earlier change th_z - in_z?
# Because in that earlier loop we fixed wrist_roll = 1.0..1.56 AND left shoulder_yaw/roll near q0!
# Let's check what happens when we optimize R_hand directly using all 7 arm joints!

T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)
p_th_loc = (T_inv0 @ np.append(kin.position(q0, "right_thumb_DP", (0.015, 0, 0)), 1.0))[:3]
p_in_loc = (T_inv0 @ np.append(kin.position(q0, "right_index_DP", (0.015, 0, 0)), 1.0))[:3]
v_pinch_loc = p_in_loc - p_th_loc
v_pinch_loc /= np.linalg.norm(v_pinch_loc)
print("v_pinch_loc (unit vector from thumb pad to index pad in hand frame):", np.round(v_pinch_loc, 4))

# Also vector from PALM_POINT to pinky_MP in hand frame:
p_pinky_loc = (T_inv0 @ np.append(kin.position(q0, "right_pinky_MP"), 1.0))[:3]
print("p_pinky_MP_loc:", np.round(p_pinky_loc, 4))
print("PALM_POINT_loc:", np.round(PALM_POINT["right"], 4))

