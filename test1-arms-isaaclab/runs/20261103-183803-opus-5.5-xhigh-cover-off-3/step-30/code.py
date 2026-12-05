from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
L0 = obs["perceived_objects"]["bedding_landmarks"]
for s in ["left","right"]:
    print(s, "hand", np.round(obs["bodies"][f"{s}_hand_C_MC"],3))
o = robot.walk_to(1.08, -1.45, yaw=np.pi/2, duration=2.5)
L1 = o["perceived_objects"]["bedding_landmarks"]
mv = max(np.linalg.norm(np.array(L1[k])-np.array(L0[k])) for k in L0)
print("walked", np.round(o["base_pose_xyzw"][:2],3), "max landmark move", round(mv,3))
if mv < 0.08:
    o = robot.walk_to(0.23, -1.42, yaw=np.pi/2, duration=2.5)
    print("walked", np.round(o["base_pose_xyzw"][:2],3))
L = o["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_2","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_head_xneg","cover_corner_head_xneg"]:
    print(k, np.round(L[k],3))
e = o["perceived_objects"]["bedding_extent"]
print("cover", np.round(e["duvet_cover"]["bbox_min"],3), np.round(e["duvet_cover"]["bbox_max"],3), "duvet", np.round(e["duvet"]["bbox_min"],3), np.round(e["duvet"]["bbox_max"],3))
for s in ["left","right"]:
    print(s, "pinch", np.round(hand_point(o, s),3), {j: round(o["joint_pos"][j],3) for j in [f"{s}_thumb_CMC_FE", f"{s}_thumb_CMC_AA", f"{s}_index_MCP_FE"]})

