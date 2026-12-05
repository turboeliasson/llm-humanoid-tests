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
def pose_ik(q0, side, target, Rt, point="thumb", wrot=1.0, iters=200):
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
def lm(o, keys):
    L = o["perceived_objects"]["bedding_landmarks"]
    return {k: np.round(L[k],3).tolist() for k in keys}
KEYS = ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos"]
for s in ["left","right"]:
    T = kin.fk(q, f"{s}_thumb_DP"); Ti = kin.fk(q, f"{s}_index_DP")
    print(s, "thumb x-axis", np.round(T[:3,0],2), "thumb pad n", np.round(T[:3,1],2), "index x-axis", np.round(Ti[:3,0],2), "index pad n", np.round(Ti[:3,1],2))
Rnow = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
tq = dict(q)
for s in ["left","right"]:
    t,i = pads(q, s)
    tgt = t + np.array([0, 1.10 - (-t[1]) if False else (-1.097 - t[1]), 0.0])
    qs, pe, re = pose_ik(q, s, tgt, Rnow[s], point="thumb")
    print(s, "touch perr %.4f rerr %.3f"%(pe,re), "thumb tgt", np.round(tgt,3))
    tq.update(arm_t(qs, (s,)))
o = robot.move_joints(arm_t(tq), 1.5, intent="move both open pinch grips forward so the thumb pads touch the front face of the duvet's hanging foot edge, below the cover's top-layer edge", expect="thumb pads lightly press the duvet foot edge; cover and duvet barely move")
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "thumb", np.round(t,3), "index", np.round(i,3))
print("lag", o["right_finger_lag_rad"])
print(lm(o, KEYS))
# close pinch
cl = {}
for s in ["left","right"]:
    cl[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.19)
    cl[f"{s}_index_MCP_FE"] = 1.20
    cl[f"{s}_index_PIP"] = 0.75
o = robot.move_joints(cl, 1.5, intent="close both pinches: thumb pads come down/back and index pads up, gathering a fold of the duvet's hanging foot edge between them", expect="fingers squeeze a fold of the duvet edge; cloth moves only a little")
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "closed thumb", np.round(t,3), "index", np.round(i,3), "gap", round(float(np.linalg.norm(t-i)),3))
print("lag after close", o["right_finger_lag_rad"])
print(lm(o, KEYS))
print("duvet bbox", o["perceived_objects"]["bedding_extent"]["duvet"])

