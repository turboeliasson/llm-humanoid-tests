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
KEYS = ["cover_opening_bottom_1","cover_opening_bottom_3","cover_opening_top_1","cover_opening_top_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]
def L(o): return {k: np.array(o["perceived_objects"]["bedding_landmarks"][k]) for k in KEYS}
def report(o, L0, tag):
    L1 = L(o); e = o["perceived_objects"]["bedding_extent"]
    print(tag, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()}, "base", np.round(o["base_pose_xyzw"][:2],3),
          "duvet min", np.round(e["duvet"]["bbox_min"],3), "max", np.round(e["duvet"]["bbox_max"],3))
    print("   ", {k: np.round(L1[k]-L0[k],3).tolist() for k in KEYS})
    return L1, e
def thumb_xlate(qbase, d):
    tq = dict(qbase)
    for s in ["left","right"]:
        Rc = kin.fk(qbase, f"{s}_thumb_DP")[:3,:3]; t,i = pads(qbase, s)
        a, pe, re = ik(qbase, s, t + np.array(d), Rc, f"{s}_thumb_DP"); tq.update(arm_t(a,(s,)))
    return tq
L0 = L(obs)
seedJ = {"left": [0.1253,-0.0185,0.092,0.0404,-1.3974,0.1754,0.939], "right": [0.1103,-0.192,0.13,0.0309,1.4965,0.0597,-1.008]}
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.19); op[f"{s}_index_MCP_FE"] = 0.65; op[f"{s}_index_PIP"] = 0.55
seed = dict(q); seed.update(op)
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], seedJ[s]): seed[j] = v
X = {"left": 0.03, "right": 0.43}
pre = dict(seed); press = dict(seed)
for s in ["left","right"]:
    Rs = kin.fk(seed, f"{s}_thumb_DP")[:3,:3]
    a, pe, re = ik(seed, s, (X[s], -1.17, 0.595), Rs, f"{s}_thumb_DP"); pre.update(arm_t(a,(s,)))
    b, pe2, re2 = ik(a, s, (X[s], -1.080, 0.595), Rs, f"{s}_thumb_DP"); press.update(arm_t(b,(s,)))
# open & retreat
o = robot.move_joints(op, 0.8, intent="open both hands to release", expect="nothing held")
o = robot.move_joints(arm_t(thumb_xlate(dict(o["joint_pos"]), [0,-0.06,0.02])), 0.8, intent="back the open hands away from the bedding", expect="no contact")
o = robot.move_joints(arm_t(pre), 1.2, intent="place open pinches just in front of the duvet foot face", expect="no contact")
o = robot.move_joints(arm_t(press), 1.0, intent="touch thumb pads lightly onto the duvet's hanging foot face", expect="light contact")
report(o, L0, "press")
# close thumbs first (drag the duvet lip out), then index up
c1 = {f"{s}_thumb_CMC_AA": clipq(f"{s}_thumb_CMC_AA", 0.19) for s in ["left","right"]}
o = robot.move_joints(c1, 1.2, intent="sweep both thumbs down and back to drag a lip of the duvet's foot edge outward", expect="duvet foot edge bulges toward the robot")
c2 = {}
for s in ["left","right"]:
    c2[f"{s}_index_MCP_FE"] = 1.25; c2[f"{s}_index_PIP"] = 0.8
o = robot.move_joints(c2, 1.2, intent="raise both index fingers to pinch the duvet lip against the thumbs", expect="duvet lip squeezed between thumb and index")
report(o, L0, "close")
o = robot.move_joints(arm_t(thumb_xlate(dict(o["joint_pos"]), [0,-0.06,0.06])), 1.5, intent="pull the pinched duvet lip back and up 6 cm", expect="duvet foot edge follows the hands out of the opening; cover bottom layer stays")
L1, e = report(o, L0, "pull")
ok = e["duvet"]["bbox_min"][1] < -1.15 and max(abs(L1["cover_opening_bottom_1"][1]-L0["cover_opening_bottom_1"][1]), abs(L1["cover_opening_bottom_3"][1]-L0["cover_opening_bottom_3"][1])) < 0.03
print("grip ok", ok)
if ok:
    o = robot.walk_to(0.23, -1.70, yaw=np.pi/2, duration=3.0)
    L1, e = report(o, L0, "walked back")
for s in ["left","right"]:
    t,i = pads(o["joint_pos"], s); print(s, "thumb", np.round(t,3), "index", np.round(i,3))
print("ARMS", {j: round(o["joint_pos"][j],4) for s in ["left","right"] for j in ARM_JOINTS[s]})

