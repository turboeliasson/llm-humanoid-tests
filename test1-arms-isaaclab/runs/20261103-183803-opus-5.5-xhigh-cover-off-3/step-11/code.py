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
def mkR(xa, ya):
    x = np.array(xa,float); x/=np.linalg.norm(x); y = np.array(ya,float); y -= x*np.dot(x,y); y/=np.linalg.norm(y)
    return np.column_stack([x,y,np.cross(x,y)])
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
KEYS = ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_head_xneg","cover_corner_head_xpos"]
def L(o): return {k: np.array(o["perceived_objects"]["bedding_landmarks"][k]) for k in KEYS}
def report(o, L0, tag):
    L1 = L(o); e = o["perceived_objects"]["bedding_extent"]
    print(tag, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()}, "base", np.round(o["base_pose_xyzw"][:3],3))
    print(tag, "duvet bbox", np.round(e["duvet"]["bbox_min"],3), np.round(e["duvet"]["bbox_max"],3), "cover bbox", np.round(e["duvet_cover"]["bbox_min"],3), np.round(e["duvet_cover"]["bbox_max"],3))
    for k in KEYS: print("  ", k, np.round(L1[k],3), "d", np.round(L1[k]-L0[k],3))
    return L1, e
L0 = L(obs)
RT = {"left": mkR((0.08,0.78,-0.62),(0.33,-0.6,-0.73)), "right": mkR((-0.19,0.73,-0.66),(-0.2,-0.68,-0.7))}
X = {"left": 0.03, "right": 0.43}
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.19); op[f"{s}_index_MCP_FE"] = 0.55; op[f"{s}_index_PIP"] = 0.45
qo = dict(q); qo.update(op)
via = dict(qo); pre = dict(qo); press = dict(qo)
for s in ["left","right"]:
    a, pe, re = ik(qo, s, (X[s], -1.20, 0.86), RT[s], f"{s}_thumb_DP", wrot=0.3); via.update(arm_t(a,(s,)))
    b, pe2, re2 = ik(a, s, (X[s], -1.17, 0.585), RT[s], f"{s}_thumb_DP"); pre.update(arm_t(b,(s,)))
    c, pe3, re3 = ik(b, s, (X[s], -1.060, 0.585), RT[s], f"{s}_thumb_DP"); press.update(arm_t(c,(s,)))
    t,i = pads(press, s)
    print(s, "via %.3f/%.2f pre %.3f/%.2f press %.3f/%.2f"%(pe,re,pe2,re2,pe3,re3), "press thumb", np.round(t,3), "index", np.round(i,3))
o = robot.move_joints({**op, **arm_t(via)}, 2.0, intent="open both pinches and move the hands back and up, away from the cover top, in front of the foot end", expect="hands leave the bedding; nothing moves")
o = robot.move_joints(arm_t(pre), 1.5, intent="lower both open pinches in front of the duvet's hanging foot face", expect="no contact; nothing moves")
o = robot.move_joints(arm_t(press), 1.2, intent="press thumb pads ~3 cm into the duvet's hanging foot face below the top-layer edge", expect="duvet foot face pushed in a little")
report(o, L0, "press")
cl = {}
for s in ["left","right"]:
    cl[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", 0.25); cl[f"{s}_index_MCP_FE"] = clipq(f"{s}_index_MCP_FE", 1.5); cl[f"{s}_index_PIP"] = 1.0
o = robot.move_joints(cl, 1.5, intent="close both pinches hard to grip a fold of the duvet foot edge", expect="duvet fabric squeezed between thumb and index")
report(o, L0, "close")
q2 = dict(o["joint_pos"]); R2 = {s: kin.fk(q2, f"{s}_thumb_DP")[:3,:3] for s in ["left","right"]}
pull = dict(q2)
for s in ["left","right"]:
    t,i = pads(q2, s); a, pe, re = ik(q2, s, t + np.array([0,-0.09,0.0]), R2[s], f"{s}_thumb_DP"); pull.update(arm_t(a,(s,)))
o = robot.move_joints(arm_t(pull), 1.5, intent="pull the gripped duvet foot edge straight back horizontally 9 cm", expect="the duvet slides out of the cover opening toward the robot; the cover's bottom-layer edge stays")
L1, e = report(o, L0, "pull")
dby = e["duvet"]["bbox_min"][1]
shift_b = max(abs(L1["cover_opening_bottom_1"][1]-L0["cover_opening_bottom_1"][1]), abs(L1["cover_opening_bottom_3"][1]-L0["cover_opening_bottom_3"][1]))
print("duvet min y", dby, "bottom shift", round(shift_b,3))
if dby < -1.16 and shift_b < 0.03:
    o = robot.walk_to(0.23, -1.70, yaw=np.pi/2, duration=3.0)
    L1, e = report(o, L0, "walk back 0.3")
else:
    print("no walk: grip not confirmed")

