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
def ik(q0, side, target, Rt, link_rot, wrot=0.3, iters=300):
    js = ARM_JOINTS[side]; qq = dict(q0)
    def P(qx):
        t,i = pads(qx, side); return (t+i)/2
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
    e = o["perceived_objects"]["bedding_extent"]; L = o["perceived_objects"]["bedding_landmarks"]
    hp = [np.round((pads(o["joint_pos"],s)[0]+pads(o["joint_pos"],s)[1])/2,3).tolist() for s in ["left","right"]]
    print(tag, "hands", hp, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()})
    print("   cover min", np.round(e["duvet_cover"]["bbox_min"],3), "max", np.round(e["duvet_cover"]["bbox_max"],3))
    print("   duvet min", np.round(e["duvet"]["bbox_min"],3), "max", np.round(e["duvet"]["bbox_max"],3), "center", np.round(e["duvet"]["center"],3))
    print("   duvet head", np.round(L["duvet_corner_head_xneg"],3), np.round(L["duvet_corner_head_xpos"],3), "cover head", np.round(L["cover_corner_head_xneg"],3), np.round(L["cover_corner_head_xpos"],3))
    return e
R0 = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
X = {"left": 0.43, "right": 0.03}
# squeeze harder first
sq = {}
for s in ["left","right"]:
    sq[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.3); sq[f"{s}_index_MCP_FE"] = 1.1
o = robot.move_joints(sq, 0.6, intent="squeeze the pinch a bit harder on the cover seam", expect="no cloth motion")
cur = dict(o["joint_pos"])
tq = dict(cur)
for s in ["left","right"]:
    a, pe, re = ik(cur, s, (X[s], 1.06, 1.15), R0[s], f"{s}_hand_C_MC"); tq.update(arm_t(a,(s,)))
    print("ik", s, "perr %.3f rerr %.3f"%(pe,re))
o = robot.move_joints(arm_t(tq), 2.0, intent="lift the cover's head end higher so the duvet's weight pulls it out of the pinch and it slides back down", expect="the duvet slips down inside the cover back onto the bed while the cover's head edge stays in the hands")
e = rep(o, "lift high")
cur = dict(o["joint_pos"])
# small shake: down-up oscillation of 5 cm
for k in range(2):
    for dz in (-0.06, 0.0):
        tq = dict(cur)
        for s in ["left","right"]:
            t,i = pads(cur, s); a, pe, re = ik(cur, s, (t+i)/2 + np.array([0,0,dz]), kin.fk(cur, f"{s}_hand_C_MC")[:3,:3], f"{s}_hand_C_MC", wrot=1.0); tq.update(arm_t(a,(s,)))
        o = robot.move_joints(arm_t(tq), 0.35, intent="small quick shake of the held cover head end to help the duvet slide down out of it", expect="cover jiggles; duvet settles down onto the bed")
e = rep(o, "after shake")

