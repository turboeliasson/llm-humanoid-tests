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
        t,i = pads(qx, side); return i if point=="index" else (t+i)/2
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
def rep(o, tag):
    e = o["perceived_objects"]["bedding_extent"]
    hp = [np.round((pads(o["joint_pos"],s)[0]+pads(o["joint_pos"],s)[1])/2,3).tolist() for s in ["left","right"]]
    print(tag, "hands", hp, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()})
    print("   cover min", np.round(e["duvet_cover"]["bbox_min"],3), "max", np.round(e["duvet_cover"]["bbox_max"],3), "| duvet min", np.round(e["duvet"]["bbox_min"],3), "max", np.round(e["duvet"]["bbox_max"],3))
    return e
# 1) unjam left thumb
o = robot.move_joints({"left_thumb_CMC_FE": 1.3}, 0.8, intent="swing the left thumb outward to unjam it from the index", expect="left thumb separates from index")
o = robot.move_joints({"left_index_MCP_FE": 0.6, "left_index_PIP": 0.3}, 0.6, intent="lower left index", expect="left index moves down")
o = robot.move_joints({"left_thumb_CMC_AA": -0.15}, 0.5, intent="raise left thumb", expect="left thumb up")
o = robot.move_joints({"left_thumb_CMC_FE": clipq("left_thumb_CMC_FE", 1.8)}, 0.6, intent="swing left thumb back over the index", expect="left thumb above index")
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "thumb", np.round(t,3), "index", np.round(i,3), "gap", np.round(t-i,3))
print("left joints", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_FE","left_thumb_CMC_AA","left_index_MCP_FE"]})
q = dict(o["joint_pos"])
e0 = o["perceived_objects"]["bedding_extent"]
ymax = e0["duvet_cover"]["bbox_max"][1]
print("cover max y", ymax, "duvet max y", e0["duvet"]["bbox_max"][1])
# hand shape
H = {}
for s in ["left","right"]:
    H[f"{s}_index_MCP_FE"] = 0.6; H[f"{s}_index_PIP"] = 0.3; H[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.1)
qh = dict(q); qh.update(H)
init = {"left": [0.033,-0.129,0.33,-0.497,-1.387,0.33,0.842], "right": [0.091,-0.222,-0.04,-0.473,1.557,-0.018,-0.858]}
qr = dict(qh)
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], init[s]): qr[j] = clipq(j, v)
R0 = {s: kin.fk(qr, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
X = {"left": 0.43, "right": 0.03}
cfg = {}; prev = None
for name, (y,z) in [("pre",(ymax+0.06,0.67)),("down",(ymax+0.05,0.617)),("slide",(ymax-0.02,0.617))]:
    base = qr if prev is None else cfg[prev]; tq = dict(base)
    for s in ["left","right"]:
        a, pe, re = ik(base, s, (X[s], y, z), R0[s], f"{s}_hand_C_MC"); tq.update(arm_t(a,(s,)))
        print(name, s, "perr %.4f rerr %.3f"%(pe,re))
    cfg[name] = tq; prev = name
o = robot.move_joints({**H, **arm_t(cfg["pre"])}, 1.5, intent="hover both pinches above the bare mattress just beyond the cover's head seam", expect="no cloth contact")
o = robot.move_joints(arm_t(cfg["down"]), 1.0, intent="lower index fingertips onto the bare mattress beyond the head seam", expect="fingertips touch mattress")
o = robot.move_joints(arm_t(cfg["slide"]), 1.2, intent="slide index fingertips under the cover's head seam", expect="cover head edge rides onto index fingers")
cl = {}
for s in ["left","right"]:
    cl[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.25); cl[f"{s}_index_MCP_FE"] = 1.0; cl[f"{s}_index_PIP"] = 0.55
o = robot.move_joints(cl, 1.0, intent="pinch the cover's head seam (the duvet edge may be inside it)", expect="cover head edge squeezed")
rep(o, "closed")
qc = dict(o["joint_pos"]); tq = dict(qc)
for s in ["left","right"]:
    a, pe, re = ik(qc, s, (X[s], 0.97, 0.95), kin.fk(qc, f"{s}_hand_C_MC")[:3,:3], f"{s}_hand_C_MC", point="mid", wrot=0.3); tq.update(arm_t(a,(s,)))
o = robot.move_joints(arm_t(tq), 2.0, intent="lift the pinched cover head end up to about 0.95 m", expect="the cover's head end rises; the duvet's head end may rise with it")
rep(o, "lifted")
print("ARMS", {j: round(o["joint_pos"][j],4) for s in ["left","right"] for j in ARM_JOINTS[s]})

