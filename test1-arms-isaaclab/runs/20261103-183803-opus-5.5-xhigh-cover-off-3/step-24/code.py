from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
for j in ["left_thumb_CMC_FE","left_thumb_CMC_AA","left_thumb_MCP_FE","left_thumb_MCP_AA","left_thumb_IP","left_index_MCP_FE","left_index_PIP","left_index_DIP"]:
    print(j, round(q[j],3), kin.limits[j])
# explicit open command for left only, slow
op = {"left_thumb_CMC_AA": -0.15, "left_index_MCP_FE": 0.6, "left_index_PIP": 0.3, "left_thumb_MCP_FE": -0.3, "left_thumb_IP": 0.2}
o = robot.move_joints(op, 1.5, intent="open the left hand fingers", expect="left thumb and index separate; no cloth motion")
print({j: round(o["joint_pos"][j],3) for j in op})
def pads(qq, side):
    t = kin.position(qq, f"{side}_thumb_DP", PAD_POINT["thumb"]); i = kin.position(qq, f"{side}_index_DP", PAD_POINT["index"])
    return t, i
for s in ["left","right"]:
    tt,i = pads(o["joint_pos"], s); print(s, "thumb", np.round(tt,3), "index", np.round(i,3))
print("bodies", {k: np.round(v,3).tolist() for k,v in o["bodies"].items() if k.startswith("left")})
e = o["perceived_objects"]["bedding_extent"]
print("cover max", e["duvet_cover"]["bbox_max"], "duvet max", e["duvet"]["bbox_max"])

