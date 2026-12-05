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
def pose_ik(q0, side, target, Rt, point="mid", wrot=1.0, iters=200):
    link = f"{side}_hand_C_MC"; js = ARM_JOINTS[side]; qq = dict(q0)
    def P(qx):
        t,i = pads(qx, side); return t if point=="thumb" else (t+i)/2
    for it in range(iters):
        T = kin.fk(qq, link); p = P(qq)
        e = np.concatenate([np.array(target)-p, rotvec(Rt @ T[:3,:3].T)*wrot])
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 0.02: break
        J = np.zeros((6, len(js))); h=1e-4
        for k,j in enumerate(js):
            q2 = dict(qq); q2[j] += h
            T2 = kin.fk(q2, link)
            J[:,k] = np.concatenate([(P(q2)-p)/h, rotvec(T2[:3,:3] @ T[:3,:3].T)/h*wrot])
        dq = J.T @ np.linalg.solve(J@J.T + 0.03**2*np.eye(6), e)
        for k,j in enumerate(js):
            qq[j] = clipq(j, qq[j] + float(np.clip(dq[k], -0.15, 0.15)))
    T = kin.fk(qq, link)
    return qq, np.linalg.norm(np.array(target)-P(qq)), np.linalg.norm(rotvec(Rt @ T[:3,:3].T))
def arm_t(qq, sides=("left","right")):
    return {j: qq[j] for s in sides for j in ARM_JOINTS[s]}
KEYS = ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]
def L(o): return {k: np.array(o["perceived_objects"]["bedding_landmarks"][k]) for k in KEYS}
def report(o, L0, tag):
    L1 = L(o)
    print(tag, "lag", o["right_finger_lag_rad"])
    print(tag, "duvet bbox_min", o["perceived_objects"]["bedding_extent"]["duvet"]["bbox_min"])
    for k in KEYS: print("  ", k, np.round(L1[k],3), "d", np.round(L1[k]-L0[k],3))
L0 = L(obs)
Rnow = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
# 1) open
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.19); op[f"{s}_index_MCP_FE"] = 0.65; op[f"{s}_index_PIP"] = 0.55
qo = dict(q); qo.update(op)
# 2) pre and press positions for thumb pad
X = {"left": 0.03, "right": 0.43}
pre = dict(qo); press = dict(qo)
for s in ["left","right"]:
    qs, pe, re = pose_ik(qo, s, (X[s], -1.16, 0.59), Rnow[s], point="thumb"); pre.update(arm_t(qs,(s,)))
    print(s, "pre perr %.4f rerr %.3f"%(pe,re))
    qs2, pe, re = pose_ik(qs, s, (X[s], -1.072, 0.59), Rnow[s], point="thumb"); press.update(arm_t(qs2,(s,)))
    print(s, "press perr %.4f rerr %.3f"%(pe,re))
    t,i = pads(press, s); print(s, "press thumb", np.round(t,3), "index", np.round(i,3))
o = robot.move_joints({**op, **arm_t(pre)}, 1.2, intent="re-open both pinches and position thumbs just in front of the duvet's hanging foot face, below the cover top-layer edge", expect="no cloth contact; nothing moves")
o = robot.move_joints(arm_t(press), 1.2, intent="press both thumb pads ~2 cm into the duvet's hanging foot face", expect="duvet foot face is pushed in slightly; cover top layer edge stays")
report(o, L0, "after press")
cl = {}
for s in ["left","right"]:
    cl[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.19); cl[f"{s}_index_MCP_FE"] = 1.25; cl[f"{s}_index_PIP"] = 0.8
o = robot.move_joints(cl, 1.5, intent="close both pinches to gather a fold of the duvet foot face between thumb and index", expect="duvet fabric bunches between the fingers")
report(o, L0, "after close")
q2 = dict(o["joint_pos"]); R2 = {s: kin.fk(q2, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
pull = dict(q2)
for s in ["left","right"]:
    t,i = pads(q2, s); qs, pe, re = pose_ik(q2, s, (t+i)/2 + np.array([0,-0.06,0.04]), R2[s]); pull.update(arm_t(qs,(s,)))
o = robot.move_joints(arm_t(pull), 1.5, intent="test pull: move both pinches 6 cm back and 4 cm up", expect="the duvet's foot edge follows the hands out of the opening; the cover's bottom-layer edge stays")
report(o, L0, "after pull")
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "pads", np.round(t,3), np.round(i,3))

