from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
MARG=0.15
def clipq(name, v):
    lo,hi = kin.limits[name]; return float(np.clip(v, lo+MARG, hi-MARG))
def pads(qq, side):
    t = kin.position(qq, f"{side}_thumb_DP", PAD_POINT["thumb"]); i = kin.position(qq, f"{side}_index_DP", PAD_POINT["index"])
    return t, i
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.19); op[f"{s}_index_MCP_FE"] = 0.6; op[f"{s}_index_PIP"] = 0.3
    op[f"{s}_thumb_MCP_FE"] = clipq(f"{s}_thumb_MCP_FE", -0.37); op[f"{s}_thumb_IP"] = 0.15
o = robot.move_joints(op, 0.8, intent="fully open both hands", expect="fingers open; cloth released")
print("left hand joints", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_AA","left_thumb_MCP_FE","left_index_MCP_FE","left_index_PIP"]})
init = {"left": [0.033,-0.129,0.33,-0.497,-1.387,0.33,0.842], "right": [0.091,-0.222,-0.04,-0.473,1.557,-0.018,-0.858]}
t = {}
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], init[s]): t[j] = clipq(j, v)
o = robot.move_joints(t, 1.5, intent="pull both open hands back up to the initial carry pose, clear of the cloth", expect="hands leave the cloth; any cloth caught on the left hand falls back onto the bed")
for s in ["left","right"]:
    tt,i = pads(o["joint_pos"], s); print(s, "thumb", np.round(tt,3), "index", np.round(i,3))
print("left hand joints", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_AA","left_thumb_MCP_FE","left_index_MCP_FE","left_index_PIP"]})
e = o["perceived_objects"]["bedding_extent"]; L = o["perceived_objects"]["bedding_landmarks"]
print("cover", e["duvet_cover"]); print("duvet", e["duvet"])
for k,v in L.items(): print(" ", k, np.round(v,3))
ans = jev.ask(o, {"caught": ("noul", "Is any cloth (cover or duvet) caught on or hanging from the robot's hands or arms?"),
                  "pile": ("noul", "Is the head end of the duvet cover bunched up or folded over on top of itself?")})
print("JEV", ans)

