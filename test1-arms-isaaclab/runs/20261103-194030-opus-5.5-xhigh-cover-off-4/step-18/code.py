from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def T_hand(q, side): return kin.fk(q, f"{side}_hand_C_MC")
def loc(q, side, link, off=(0,0,0)):
    T = T_hand(q, side); p = np.array(kin.position(q, f"{side}_{link}", off)); return T[:3,:3].T @ (p - T[:3,3])
def locdir(q, side, link, axis):
    return T_hand(q, side)[:3,:3].T @ kin.fk(q, f"{side}_{link}")[:3,axis]
side="right"; H = HAND_JOINTS[side]
# print link positions of index chain at straight
q = dict(q0)
for j in H["index"]+H["middle"]: q[j]=0.0
for lk in ["index_MCP_FE_link","index_PP","index_MP","index_DP"]:
    try: print(lk, np.round(loc(q, side, lk),3))
    except Exception as e: print(lk, "err", e)
print([c for c in kin.chain("right_index_DP")][-6:])
for mcp, pip, dip in [(1.42,1.5,0.6),(1.42,1.3,0.4),(1.3,1.5,0.8),(1.2,1.6,0.6)]:
    q = dict(q0)
    for f in ["index","middle"]:
        q[H[f][0]]=mcp; q[H[f][1]]=0.0; q[H[f][2]]=pip; q[H[f][3]]=dip
    ip = loc(q, side, "index_DP", PAD_POINT["index"]); inn = locdir(q, side, "index_DP", 1)
    mp = loc(q, side, "middle_DP", PAD_POINT["middle"])
    tip = loc(q, side, "index_DP", (0.03,0,0))
    print(f"U mcp{mcp} pip{pip} dip{dip}: index pad {np.round(ip,3)} normal {np.round(inn,2)} tip {np.round(tip,3)} middle pad {np.round(mp,3)}")
# thumb configs
q = dict(q0)
for cmc in [0.0, 0.5, 1.0, 1.4]:
    for aa in [-0.2, 0.2]:
        for mcpf in [-0.4, 0.3, 0.9]:
            q[H["thumb"][0]]=cmc; q[H["thumb"][1]]=aa; q[H["thumb"][2]]=mcpf; q[H["thumb"][3]]=0.0; q[H["thumb"][4]]=0.3
            tp = loc(q, side, "thumb_DP", PAD_POINT["thumb"]); tn = locdir(q, side, "thumb_DP", 1)
            print(f"thumb cmc{cmc} aa{aa} mcp{mcpf}: pad {np.round(tp,3)} normal {np.round(tn,2)}")

