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
def pose_ik(q0, side, target, Rt, wrot=0.5, iters=250):
    link = f"{side}_hand_C_MC"; js = ARM_JOINTS[side]; qq = dict(q0)
    def P(qx):
        t,i = pads(qx, side); return (t+i)/2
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
KEYS = ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_foot_xneg","duvet_corner_foot_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos"]
def L(o): return {k: np.array(o["perceived_objects"]["bedding_landmarks"][k]) for k in KEYS}
def report(o, L0, tag):
    L1 = L(o); e = o["perceived_objects"]["bedding_extent"]
    print(tag, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()})
    print(tag, "duvet bbox", np.round(e["duvet"]["bbox_min"],3), np.round(e["duvet"]["bbox_max"],3), "cover bbox", np.round(e["duvet_cover"]["bbox_min"],3), np.round(e["duvet_cover"]["bbox_max"],3))
    for k in KEYS: print("  ", k, np.round(L1[k],3), "d", np.round(L1[k]-L0[k],3))
    return L1
L0 = L(obs)
R0 = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
X = {s: (pads(q,s)[0]+pads(q,s)[1])[0]/2 for s in ["left","right"]}
def plan_to(qbase, y, z):
    tq = dict(qbase)
    for s in ["left","right"]:
        qs, pe, re = pose_ik(qbase, s, (X[s], y, z), R0[s]); tq.update(arm_t(qs,(s,)))
        print(s, "-> (%.2f,%.2f) perr %.4f rerr %.3f"%(y,z,pe,re))
    return tq
p1 = plan_to(q, -1.22, 0.95)
o = robot.move_joints(arm_t(p1), 2.5, intent="lift the pinched duvet foot edge straight up out of the cover opening", expect="the duvet's foot part is drawn up out of the opening toward the hands; the cover's bottom layer stays on the bed")
Lc = report(o, L0, "lift")
db = abs(Lc["cover_opening_bottom_1"][1]-L0["cover_opening_bottom_1"][1]) + abs(Lc["cover_opening_bottom_3"][1]-L0["cover_opening_bottom_3"][1])
tl = o["right_finger_lag_rad"]["thumb"]
print("bottom-edge shift", round(db,3))
if db < 0.10:
    p2 = plan_to(dict(o["joint_pos"]), -0.85, 0.97)
    o = robot.move_joints(arm_t(p2), 2.5, intent="carry the duvet's foot edge forward over the top of the cover toward the head end", expect="the duvet's foot part folds back over the cover top; the cover stays")
    Lc = report(o, L0, "forward")
    p3 = plan_to(dict(o["joint_pos"]), -0.74, 0.80)
    o = robot.move_joints(arm_t(p3), 2.0, intent="lower the duvet's folded-back foot edge onto the top of the cover", expect="duvet edge comes down onto the cover top")
    Lc = report(o, L0, "lower")
    for s in ["left","right"]:
        t,i = pads(o["joint_pos"], s); print(s, "pads", np.round((t+i)/2,3))
else:
    print("STOP: cover moving")

