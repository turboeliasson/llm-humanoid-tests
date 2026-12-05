from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
MARG=0.15
def clipq(name, v):
    lo,hi = kin.limits[name]; return float(np.clip(v, lo+MARG, hi-MARG))
def rotvec(R):
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-6: return np.zeros(3)
    w = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(th))
    return w*th
def pads(qq, side):
    t = kin.position(qq, f"{side}_thumb_DP", PAD_POINT["thumb"]); i = kin.position(qq, f"{side}_index_DP", PAD_POINT["index"])
    return t, i
print("chain sample", kin.chain("right_index_DP") if callable(kin.chain) else kin.chain)
def finger_low(qq, side):
    zs = {}
    for f in ["middle","ring","pinky"]:
        zs[f] = min(kin.position(qq, f"{side}_{f}_DP", (0,0,0))[2], kin.position(qq, f"{side}_{f}_DP", PAD_POINT[f])[2])
    return zs
for s in ["left","right"]:
    t,i = pads(q, s); print(s, "thumb", np.round(t,3), "index", np.round(i,3), "others", {k: round(v,3) for k,v in finger_low(q,s).items()})
# variants of curling the other fingers
best = None
for mcp in [0.1, 0.6, 1.0, 1.4]:
    for pip in [1.0, 1.5]:
        qq = dict(q)
        for f in ["middle","ring","pinky"]:
            qq[f"right_{f}_MCP_FE"] = clipq(f"right_{f}_MCP_FE", mcp); qq[f"right_{f}_PIP"] = clipq(f"right_{f}_PIP", pip); qq[f"right_{f}_DIP"] = clipq(f"right_{f}_DIP", 1.2)
        t,i = pads(qq, "right"); lo = min(finger_low(qq,"right").values())
        print("mcp", mcp, "pip", pip, "index z", round(i[2],3), "others min z", round(lo,3), "margin", round(lo - i[2],3))
# index variants
for imcp in [0.6, 0.95, 1.2]:
    for ipip in [0.3, 0.55, 0.9]:
        qq = dict(q); qq["right_index_MCP_FE"]=imcp; qq["right_index_PIP"]=ipip
        t,i = pads(qq, "right"); lo = min(finger_low(qq,"right").values())
        n = kin.fk(qq, "right_index_DP")[:3,1]
        print("idx mcp", imcp, "pip", ipip, "index pad", np.round(i,3), "n", np.round(n,2), "margin", round(lo-i[2],3), "thumb-index", np.round(t-i,3))

