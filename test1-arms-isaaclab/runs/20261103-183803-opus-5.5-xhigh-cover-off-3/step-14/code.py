from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
MARG=0.15
def clipq(name, v):
    lo,hi = kin.limits[name]; return float(np.clip(v, lo+MARG, hi-MARG))
init = {"left": [0.033,-0.129,0.33,-0.497,-1.387,0.33,0.842], "right": [0.091,-0.222,-0.04,-0.473,1.557,-0.018,-0.858]}
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.0); op[f"{s}_index_MCP_FE"] = 0.9; op[f"{s}_index_PIP"] = 0.5
o = robot.move_joints(op, 0.8, intent="open both hands to release the cloth", expect="nothing held, cloth unchanged")
# first back the hands up a bit (raise), then go to initial arm pose
t = {}
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], init[s]): t[j] = clipq(j, v)
o = robot.move_joints(t, 1.5, intent="return arms to the initial carry pose, hands up and away from the bedding", expect="hands move up/back without touching cloth")
for s in ["left","right"]:
    print(s, "hand", np.round(o["bodies"][f"{s}_hand_C_MC"],3))
for wp in [(1.08, -1.45, np.pi/2), (1.08, 1.45, np.pi/2), (0.23, 1.45, -np.pi/2)]:
    try:
        o = robot.walk_to(wp[0], wp[1], yaw=wp[2], duration=3.0)
        print("walked to", wp, "base", np.round(o["base_pose_xyzw"],3))
    except Exception as e:
        print("walk failed", wp, e); break
L = o["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_head_xneg","cover_corner_head_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
    print(k, np.round(L[k],3))
print("extent", o["perceived_objects"]["bedding_extent"])
for s in ["left","right"]:
    print(s, "hand", np.round(o["bodies"][f"{s}_hand_C_MC"],3), "pinch", np.round(hand_point(o, s),3))
print("waist", [round(o["joint_pos"][j],3) for j in WAIST_JOINTS])

