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
def ik(q0, side, target, Rt, link_rot, point="thumb", wrot=1.0, iters=250):
    js = ARM_JOINTS[side]; qq = dict(q0)
    def P(qx):
        t,i = pads(qx, side); return t if point=="thumb" else (t+i)/2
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
    print(tag, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()}, "duvet min", np.round(e["duvet"]["bbox_min"],3), "bottom1/3 y", round(L["cover_opening_bottom_1"][1],3), round(L["cover_opening_bottom_3"][1],3), "base", np.round(o["base_pose_xyzw"][:2],3))
    return e, L
e0, L0 = rep(obs, "start")
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.19); op[f"{s}_index_MCP_FE"] = 0.65; op[f"{s}_index_PIP"] = 0.55; op[f"{s}_index_DIP"] = 0.15
    op[f"{s}_middle_MCP_FE"] = 0.447; op[f"{s}_middle_PIP"] = 1.385; op[f"{s}_middle_DIP"] = 1.246
    for f in ["ring","pinky"]:
        op[f"{s}_{f}_MCP_FE"] = 0.099; op[f"{s}_{f}_PIP"] = 1.55; op[f"{s}_{f}_DIP"] = 1.2
seedJ = {"left": [0.1253,-0.0185,0.092,0.0404,-1.3974,0.1754,0.939], "right": [0.1103,-0.192,0.13,0.0309,1.4965,0.0597,-1.008]}
seed = dict(q); seed.update(op)
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], seedJ[s]): seed[j] = v
X = {"left": 0.03, "right": 0.43}
pre = dict(seed); press = dict(seed)
for s in ["left","right"]:
    Rs = kin.fk(seed, f"{s}_thumb_DP")[:3,:3]
    a, pe, re = ik(seed, s, (X[s], -1.17, 0.59), Rs, f"{s}_thumb_DP"); pre.update(arm_t(a,(s,)))
    b, pe2, re2 = ik(a, s, (X[s], -1.072, 0.59), Rs, f"{s}_thumb_DP"); press.update(arm_t(b,(s,)))
    print(s, "pre %.4f/%.3f press %.4f/%.3f"%(pe,re,pe2,re2))
# back off first
qq = dict(q); tq = dict(qq)
for s in ["left","right"]:
    t,i = pads(qq, s); a, pe, re = ik(qq, s, t + np.array([0,-0.08,0.03]), kin.fk(qq, f"{s}_thumb_DP")[:3,:3], f"{s}_thumb_DP"); tq.update(arm_t(a,(s,)))
o = robot.move_joints({**op, **arm_t(tq)}, 1.0, intent="open hands and back away from the cover opening", expect="no contact")
o = robot.move_joints(arm_t(pre), 1.2, intent="position open pinches in front of the duvet's hanging foot face", expect="no contact")
o = robot.move_joints(arm_t(press), 1.0, intent="touch thumb pads lightly onto the duvet's hanging foot face", expect="light contact, nothing moves much")
rep(o, "press")
o = robot.move_joints({f"{s}_thumb_CMC_AA": clipq(f"{s}_thumb_CMC_AA", 0.19) for s in ["left","right"]} | {f"{s}_index_MCP_FE": 1.25 for s in ["left","right"]} | {f"{s}_index_PIP": 0.8 for s in ["left","right"]}, 1.5,
                      intent="close pinches to gather a lip of the duvet foot edge", expect="duvet fabric squeezed between fingers")
rep(o, "close")
qc = dict(o["joint_pos"]); tq = dict(qc)
for s in ["left","right"]:
    t,i = pads(qc, s); a, pe, re = ik(qc, s, t + np.array([0,-0.06,0.06]), kin.fk(qc, f"{s}_thumb_DP")[:3,:3], f"{s}_thumb_DP"); tq.update(arm_t(a,(s,)))
o = robot.move_joints(arm_t(tq), 1.5, intent="pull the pinched duvet lip back and up 6 cm", expect="duvet foot edge follows the hands out of the opening; cover bottom layer stays")
e, L = rep(o, "pull")
if e["duvet"]["bbox_min"][1] < -1.15:
    o = robot.walk_to(0.23, -1.77, yaw=np.pi/2, duration=2.5)
    e, L = rep(o, "walked back")

