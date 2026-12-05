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
def ik(q0, side, target, Rt, link_rot, wrot=1.0, iters=250):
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
    return qq
def arm_t(qq, sides=("left","right")):
    return {j: qq[j] for s in sides for j in ARM_JOINTS[s]}
def rep(o, tag):
    e = o["perceived_objects"]["bedding_extent"]
    hp = [np.round((pads(o["joint_pos"],s)[0]+pads(o["joint_pos"],s)[1])/2,3).tolist() for s in ["left","right"]]
    print(tag, "hands", hp, "lag", {k: round(v,3) for k,v in o["right_finger_lag_rad"].items()})
    print("   cover min", np.round(e["duvet_cover"]["bbox_min"],3), "max", np.round(e["duvet_cover"]["bbox_max"],3), "| duvet min", np.round(e["duvet"]["bbox_min"],3), "max", np.round(e["duvet"]["bbox_max"],3), "dc", np.round(e["duvet"]["center"],3))
    return e
o = robot.move_joints({"left_thumb_CMC_AA": clipq("left_thumb_CMC_AA", 0.3), "left_index_MCP_FE": 1.3, "left_index_PIP": 0.8}, 0.8, intent="drive left thumb down and left index up to separate the jammed fingers", expect="left fingers move apart")
print("left after unjam1", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_FE","left_thumb_CMC_AA","left_index_MCP_FE","left_index_PIP"]})
t,i = pads(o["joint_pos"], "left"); print("left thumb", np.round(t,3), "index", np.round(i,3))
o = robot.move_joints({"left_thumb_CMC_FE": 1.35}, 0.8, intent="swing left thumb outward", expect="left thumb swings away")
print("left after swing", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_FE","left_thumb_CMC_AA","left_index_MCP_FE"]})
rep(o, "after left release")
o = robot.move_joints({"right_thumb_CMC_AA": clipq("right_thumb_CMC_AA", 0.08), "right_index_MCP_FE": 0.88}, 0.8, intent="loosen the right pinch slightly so the thick duvet edge can slip out while the thin cover stays held", expect="duvet edge slides down out of the pinch; cover stays in hand")
rep(o, "loosened")
cur = dict(o["joint_pos"])
for k in range(2):
    for dz in (0.05, -0.0):
        tq = dict(cur)
        t,i = pads(cur, "right"); tq.update(arm_t(ik(cur, "right", (t+i)/2 + np.array([0,0,dz]), kin.fk(cur, "right_hand_C_MC")[:3,:3], "right_hand_C_MC"), ("right",)))
        o = robot.move_joints(arm_t(tq, ("right",)), 0.3, intent="quick small shake of the right hand holding the cover", expect="cover jiggles, duvet slides down")
e = rep(o, "after shake")
t,i = pads(o["joint_pos"], "right"); print("right thumb", np.round(t,3), "index", np.round(i,3))

