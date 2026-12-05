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
def ik(q0, side, target, Rt, link_rot, point="index", wrot=1.0, iters=250):
    js = ARM_JOINTS[side]; qq = dict(q0)
    def P(qx):
        t,i = pads(qx, side); return i if point=="index" else (t if point=="thumb" else (t+i)/2)
    for it in range(iters):
        T = kin.fk(qq, link_rot); p = P(qq)
        e = np.concatenate([np.array(target)-p, rotvec(Rt @ T[:3,:3].T)*wrot])
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 0.02: break
        J = np.zeros((6, len(js))); h=1e-4
        for k,j in enumerate(js):
            q2 = dict(qq); q2[j] += h
            T2 = kin.fk(q2, link_rot)
            J[:,k] = np.concatenate([(P(q2)-p)/h, rotvec(T2[:3,:3] @ T[:3,:3].T)/h*wrot])
        dq = J.T @ np.linalg.solve(J@J.T + 0.03**2*np.eye(6), e)
        for k,j in enumerate(js):
            qq[j] = clipq(j, qq[j] + float(np.clip(dq[k], -0.15, 0.15)))
    T = kin.fk(qq, link_rot)
    return qq, np.linalg.norm(np.array(target)-P(qq)), np.linalg.norm(rotvec(Rt @ T[:3,:3].T))
def arm_t(qq, sides=("left","right")):
    return {j: qq[j] for s in sides for j in ARM_JOINTS[s]}
def lows(qq, side):
    return min(min(kin.position(qq, f"{side}_{f}_DP", (0,0,0))[2], kin.position(qq, f"{side}_{f}_DP", PAD_POINT[f])[2]) for f in ["middle","ring","pinky"])
def ext(o):
    e = o["perceived_objects"]["bedding_extent"]; return e
def rep(o, tag, e0):
    e = ext(o)
    print(tag, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()})
    print("   cover max", np.round(e["duvet_cover"]["bbox_max"],3), "duvet max", np.round(e["duvet"]["bbox_max"],3), "cover min y", round(e["duvet_cover"]["bbox_min"][1],3), "duvet min y", round(e["duvet"]["bbox_min"][1],3))
    L = o["perceived_objects"]["bedding_landmarks"]
    print("   head corners cover", np.round(L["cover_corner_head_xneg"],3), np.round(L["cover_corner_head_xpos"],3), "duvet", np.round(L["duvet_corner_head_xneg"],3), np.round(L["duvet_corner_head_xpos"],3))
e0 = ext(obs)
# hand shape
H = {}
for s in ["left","right"]:
    for f in ["middle","ring","pinky"]:
        H[f"{s}_{f}_MCP_FE"] = clipq(f"{s}_{f}_MCP_FE", 1.4); H[f"{s}_{f}_PIP"] = clipq(f"{s}_{f}_PIP", 1.0); H[f"{s}_{f}_DIP"] = clipq(f"{s}_{f}_DIP", 1.2)
    H[f"{s}_index_MCP_FE"] = 0.6; H[f"{s}_index_PIP"] = 0.3; H[f"{s}_index_DIP"] = clipq(f"{s}_index_DIP", 0.15)
    for j in HAND_JOINTS[s]["thumb"]: H[j] = clipq(j, q[j])
    for f in ["index","middle","ring","pinky"]: H[f"{s}_{f}_MCP_AA"] = clipq(f"{s}_{f}_MCP_AA", q[f"{s}_{f}_MCP_AA"])
    if f"{s}_pinky_CMC" in q: H[f"{s}_pinky_CMC"] = clipq(f"{s}_pinky_CMC", q[f"{s}_pinky_CMC"])
qh = dict(q); qh.update(H)
R0 = {s: kin.fk(qh, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
X = {"left": 0.43, "right": 0.03}
cfg = {}
for name, (y,z) in [("pre",(0.965,0.665)),("down",(0.96,0.617)),("slide",(0.875,0.617))]:
    base = qh if name=="pre" else cfg[prev]
    tq = dict(base)
    for s in ["left","right"]:
        a, pe, re = ik(base, s, (X[s], y, z), R0[s], f"{s}_hand_C_MC"); tq.update(arm_t(a,(s,)))
        t,i = pads(tq, s); n = kin.fk(tq, f"{s}_index_DP")[:3,1]
        print(name, s, "perr %.4f rerr %.3f"%(pe,re), "index", np.round(i,3), "thumb", np.round(t,3), "n", np.round(n,2), "others low", round(lows(tq,s),3))
    cfg[name] = tq; prev = name
o = robot.move_joints({**H, **arm_t(cfg["pre"])}, 2.0, intent="shape both hands for an edge pinch (index extended low, thumb above) and hold them above the bare mattress just beyond the cover's head edge", expect="hands hover above the mattress head strip; no cloth contact")
rep(o, "pre", e0)
o = robot.move_joints(arm_t(cfg["down"]), 1.2, intent="lower the index fingertips onto the bare mattress just beyond the cover's head seam", expect="fingertips touch the mattress; cloth does not move")
rep(o, "down", e0)
o = robot.move_joints(arm_t(cfg["slide"]), 1.5, intent="slide the index fingertips along the mattress toward the foot so they slip under (or push up) the cover's head seam", expect="the cover's head edge rides onto the index fingers or bunches slightly; duvet unaffected")
rep(o, "slide", e0)
cl = {}
for s in ["left","right"]:
    cl[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.25); cl[f"{s}_index_MCP_FE"] = 1.0; cl[f"{s}_index_PIP"] = 0.55
o = robot.move_joints(cl, 1.2, intent="close thumb down and index up to pinch the cover's head seam", expect="cover edge squeezed between thumb and index")
rep(o, "close", e0)
qc = dict(o["joint_pos"]); lift = dict(qc)
for s in ["left","right"]:
    Rc = kin.fk(qc, f"{s}_hand_C_MC")[:3,:3]; t,i = pads(qc, s)
    a, pe, re = ik(qc, s, (t+i)/2 + np.array([0, 0.03, 0.07]), Rc, f"{s}_hand_C_MC", point="mid"); lift.update(arm_t(a,(s,)))
o = robot.move_joints(arm_t(lift), 1.2, intent="test lift: raise the pinched cover head edge 7 cm and draw it 3 cm toward the robot", expect="the cover's head edge lifts off the mattress; the duvet stays")
rep(o, "lift", e0)
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "thumb", np.round(t,3), "index", np.round(i,3))

