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
def pose_ik(q0, side, target, Rt, wrot=1.0, iters=200):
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
KEYS = ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_head_xneg","cover_corner_head_xneg"]
def L(o): return {k: np.array(o["perceived_objects"]["bedding_landmarks"][k]) for k in KEYS}
L0 = L(obs)
Rnow = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
def move_rel(qbase, d, dur, intent, expect):
    tq = dict(qbase)
    for s in ["left","right"]:
        t,i = pads(qbase, s); tgt = (t+i)/2 + np.array(d)
        qs, pe, re = pose_ik(qbase, s, tgt, Rnow[s])
        print(s, "ik perr %.4f rerr %.3f"%(pe,re), "tgt", np.round(tgt,3))
        tq.update(arm_t(qs,(s,)))
    return robot.move_joints(arm_t(tq), dur, intent=intent, expect=expect)
o = move_rel(q, [0, -0.06, 0.06], 1.5, "pull the pinched duvet foot edge back and up a little to test the grip", "the duvet's foot edge comes out of the cover opening toward the robot; the cover's bottom layer edge stays put")
L1 = L(o)
for k in KEYS: print(k, np.round(L1[k],3), "d", np.round(L1[k]-L0[k],3))
print("lag", o["right_finger_lag_rad"])
print("duvet bbox", o["perceived_objects"]["bedding_extent"]["duvet"])
print("cover bbox", o["perceived_objects"]["bedding_extent"]["duvet_cover"])
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "pads", np.round((t+i)/2,3))

