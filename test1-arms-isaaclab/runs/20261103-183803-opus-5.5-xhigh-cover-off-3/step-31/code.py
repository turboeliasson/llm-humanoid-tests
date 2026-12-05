from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

o = robot.walk_to(0.23, -1.42, yaw=np.pi/2, duration=2.5)
print("base", np.round(o["base_pose_xyzw"][:2],3))
q = dict(o["joint_pos"])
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
KEYS = ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3"]
def rep(o, tag, L0):
    e = o["perceived_objects"]["bedding_extent"]; L = o["perceived_objects"]["bedding_landmarks"]
    print(tag, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()}, "duvet min", np.round(e["duvet"]["bbox_min"],3), "cover min", np.round(e["duvet_cover"]["bbox_min"],3))
    print("   ", {k: np.round(np.array(L[k])-np.array(L0[k]),3).tolist() for k in KEYS})
    return e, L
L0 = o["perceived_objects"]["bedding_landmarks"]
H = {}
for s in ["left","right"]:
    for f in ["middle","ring","pinky"]:
        H[f"{s}_{f}_MCP_FE"] = clipq(f"{s}_{f}_MCP_FE", 1.4); H[f"{s}_{f}_PIP"] = 1.0; H[f"{s}_{f}_DIP"] = clipq(f"{s}_{f}_DIP", 1.2)
    H[f"{s}_index_MCP_FE"] = 0.6; H[f"{s}_index_PIP"] = 0.3; H[f"{s}_index_DIP"] = 0.15
    H[f"{s}_thumb_CMC_FE"] = clipq(f"{s}_thumb_CMC_FE", 1.77); H[f"{s}_thumb_MCP_FE"] = clipq(f"{s}_thumb_MCP_FE", -0.37); H[f"{s}_thumb_IP"] = 0.15
# choose thumb CMC_AA for ~4 cm vertical gap
for aa in [0.19, 0.1, 0.0, -0.1]:
    qq = dict(q); qq.update(H)
    for s in ["left","right"]: qq[f"{s}_thumb_CMC_AA"] = aa
    t,i = pads(qq, "right"); print("aa", aa, "gap", np.round(t-i,3))
AA = 0.1
for s in ["left","right"]: H[f"{s}_thumb_CMC_AA"] = AA
init = {"left": [0.033,-0.129,0.33,-0.497,-1.387,0.33,0.842], "right": [0.091,-0.222,-0.04,-0.473,1.557,-0.018,-0.858]}
qr = dict(q); qr.update(H)
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], init[s]): qr[j] = clipq(j, v)
R0 = {s: kin.fk(qr, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
X = {"left": 0.03, "right": 0.43}
yb = np.mean([L0["cover_opening_bottom_1"][1], L0["cover_opening_bottom_3"][1]]); zb = np.mean([L0["cover_opening_bottom_1"][2], L0["cover_opening_bottom_3"][2]])
zt = np.mean([L0["cover_opening_top_1"][2], L0["cover_opening_top_3"][2]])
print("bottom edge y %.3f z %.3f top z %.3f"%(yb, zb, zt))
zi = zb + 0.012
cfg = {}; prev=None
for name, (y,z) in [("pre",(yb-0.07, zi+0.01)),("ins",(yb+0.035, zi))]:
    base = qr if prev is None else cfg[prev]; tq = dict(base)
    for s in ["left","right"]:
        a, pe, re = ik(base, s, (X[s], y, z), R0[s], f"{s}_hand_C_MC"); tq.update(arm_t(a,(s,)))
        t,i = pads(tq, s); print(name, s, "perr %.4f rerr %.3f"%(pe,re), "thumb", np.round(t,3), "index", np.round(i,3))
    cfg[name] = tq; prev = name
o = robot.move_joints({**H, **arm_t(cfg["pre"])}, 1.5, intent="open fork pinch (thumb above, index below) just in front of the cover opening at the foot", expect="no contact with cloth")
o = robot.move_joints(arm_t(cfg["ins"]), 1.2, intent="insert thumbs under the cover's top-layer edge and index fingers above the bottom-layer edge, straddling the duvet's foot edge", expect="fingers slide into the opening; cloth barely moves")
rep(o, "inserted", L0)
cl = {}
for s in ["left","right"]:
    cl[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.3); cl[f"{s}_index_MCP_FE"] = 1.0; cl[f"{s}_index_PIP"] = 0.55
o = robot.move_joints(cl, 1.0, intent="close the pinch on the duvet's foot edge", expect="duvet edge squeezed between thumb and index")
rep(o, "closed", L0)
qc = dict(o["joint_pos"]); tq = dict(qc)
for s in ["left","right"]:
    t,i = pads(qc, s); a, pe, re = ik(qc, s, (t+i)/2 + np.array([0,-0.07,0.01]), kin.fk(qc, f"{s}_hand_C_MC")[:3,:3], f"{s}_hand_C_MC", point="mid"); tq.update(arm_t(a,(s,)))
o = robot.move_joints(arm_t(tq), 1.2, intent="test pull: draw the pinched duvet edge 7 cm straight out of the opening", expect="the duvet slides out toward the robot; the cover's opening edges stay")
e, L = rep(o, "pulled", L0)

