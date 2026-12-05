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
def ik(q0, side, target, Rt, link_rot, point="mid", wrot=1.0, iters=250):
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
# lower both hands back to the mattress head strip
tq = dict(q)
for s, x in [("left",0.43),("right",0.03)]:
    a, pe, re = ik(q, s, (x, 0.93, 0.67), kin.fk(q, f"{s}_hand_C_MC")[:3,:3], f"{s}_hand_C_MC", wrot=0.3); tq.update(arm_t(a,(s,)))
o = robot.move_joints(arm_t(tq), 1.5, intent="lower the held cover head end back onto the mattress", expect="cover and duvet head ends come back down onto the bed")
o = robot.move_joints({"right_thumb_CMC_AA": clipq("right_thumb_CMC_AA", -0.19), "right_index_MCP_FE": 0.6, "right_index_PIP": 0.3,
                       "left_thumb_CMC_AA": clipq("left_thumb_CMC_AA", -0.19), "left_index_MCP_FE": 0.3, "left_index_PIP": 0.2, "left_thumb_CMC_FE": 1.2}, 1.0,
                      intent="open both hands to release the cloth", expect="cloth released onto the bed")
# move left arm well away (up and outward); right back up
qq = dict(o["joint_pos"]); tq = dict(qq)
a, pe, re = ik(qq, "left", (0.75, 1.15, 0.95), kin.fk(qq, "left_hand_C_MC")[:3,:3], "left_hand_C_MC", wrot=0.2); tq.update(arm_t(a,("left",)))
t,i = pads(qq, "right"); a, pe, re = ik(qq, "right", (t+i)/2 + np.array([0,0.05,0.08]), kin.fk(qq, "right_hand_C_MC")[:3,:3], "right_hand_C_MC"); tq.update(arm_t(a,("right",)))
o = robot.move_joints(arm_t(tq), 1.2, intent="move the left hand up and out of the way and lift the right hand clear of the cloth", expect="hands leave the cloth; any cloth on the hands drops off")
e = rep(o, "released")
print("left joints", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_FE","left_thumb_CMC_AA","left_index_MCP_FE","left_index_PIP"]})
L = o["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_head_xneg","cover_corner_head_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos","cover_opening_top_2","cover_opening_bottom_2","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
    print(k, np.round(L[k],3))

