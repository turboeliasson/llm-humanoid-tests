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
def pads_mid(qq, side):
    t = kin.position(qq, f"{side}_thumb_DP", PAD_POINT["thumb"]); i = kin.position(qq, f"{side}_index_DP", PAD_POINT["index"])
    return (t+i)/2, t, i
def pose_ik(q0, side, target, Rt, wrot=1.0, iters=200):
    link = f"{side}_hand_C_MC"; js = ARM_JOINTS[side]; qq = dict(q0)
    for it in range(iters):
        T = kin.fk(qq, link); p,_,_ = pads_mid(qq, side)
        e = np.concatenate([np.array(target)-p, rotvec(Rt @ T[:3,:3].T)*wrot])
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 0.02: break
        J = np.zeros((6, len(js))); h=1e-4
        for k,j in enumerate(js):
            q2 = dict(qq); q2[j] += h
            T2 = kin.fk(q2, link); p2,_,_ = pads_mid(q2, side)
            J[:,k] = np.concatenate([(p2-p)/h, rotvec(T2[:3,:3] @ T[:3,:3].T)/h*wrot])
        dq = J.T @ np.linalg.solve(J@J.T + 0.03**2*np.eye(6), e)
        for k,j in enumerate(js):
            qq[j] = clipq(j, qq[j] + float(np.clip(dq[k], -0.15, 0.15)))
    T = kin.fk(qq, link); p,_,_ = pads_mid(qq, side)
    return qq, np.linalg.norm(np.array(target)-p), np.linalg.norm(rotvec(Rt @ T[:3,:3].T))
# hand shapes (clipped)
def hand_shape(side, open_=True):
    H = {}
    for f, js in HAND_JOINTS[side].items():
        for j in js: H[j] = clipq(j, q[j])
    p = side
    if open_:
        H[f"{p}_thumb_CMC_AA"] = clipq(f"{p}_thumb_CMC_AA", -0.19)
        H[f"{p}_index_MCP_FE"] = 0.65
    else:
        H[f"{p}_thumb_CMC_AA"] = clipq(f"{p}_thumb_CMC_AA", 0.19)
        H[f"{p}_index_MCP_FE"] = 1.15
    return H
qo = dict(q)
for s in ["left","right"]: qo.update(hand_shape(s, True))
for s in ["left","right"]:
    m,t,i = pads_mid(qo, s); print(s, "open gap", np.round(t-i,3), "mid", np.round(m,3))
qc = dict(q)
for s in ["left","right"]: qc.update(hand_shape(s, False))
for s in ["left","right"]:
    m,t,i = pads_mid(qc, s); print(s, "closed gap", np.round(t-i,3))
R0 = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
X = {"left": 0.02, "right": 0.44}
plan = {}
for name, (y,z) in {"back":(-1.21,0.76), "down":(-1.20,0.555), "touch":(-1.10,0.555)}.items():
    tq = dict(qo)
    for s in ["left","right"]:
        qs, pe, re = pose_ik(qo if name=="back" else plan_prev[s], s, (X[s], y, z), R0[s])
        for j in ARM_JOINTS[s]: tq[j] = qs[j]
        print(name, s, "perr %.4f rerr %.3f"%(pe,re), [round(qs[j],3) for j in ARM_JOINTS[s]])
    plan_prev = {s: tq for s in ["left","right"]}
    plan[name] = tq
# execute back and down
def targets_from(tq, sides=("left","right"), hands=True):
    t = {}
    for s in sides:
        for j in ARM_JOINTS[s]: t[j] = tq[j]
        if hands:
            for f,js in HAND_JOINTS[s].items():
                for j in js: t[j] = tq[j]
    return t
o = robot.move_joints(targets_from(plan["back"]), 2.0, intent="open both pinch grips and pull hands back and up off the cover, in front of the foot edge", expect="hands move back toward the robot without touching the bedding; the cloth stays still")
o = robot.move_joints(targets_from(plan["down"]), 2.0, intent="lower both open pinch grips in front of the hanging duvet foot edge, not touching it yet", expect="hands descend in front of the foot end; cloth barely moves")
for s in ["left","right"]:
    m,t,i = pads_mid(o["joint_pos"], s)
    print(s, "pads mid", np.round(m,3), "thumb", np.round(t,3), "index", np.round(i,3))
print("lag", o["right_finger_lag_rad"])
L = o["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
    print(k, np.round(L[k],3))
print("plan_touch_left", {j: round(plan["touch"][j],4) for j in ARM_JOINTS["left"]})
print("plan_touch_right", {j: round(plan["touch"][j],4) for j in ARM_JOINTS["right"]})

