from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def ik_frame(q0, link, offset, p_t, ax_t, ay_t, joints, w_rot=0.3, iters=300, margin=0.15):
    q = dict(q0)
    def err(q):
        T = kin.fk(q, link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
        return np.concatenate([p_t-p, w_rot*(ax_t-R[:,0]), w_rot*(ay_t-R[:,1])])
    for it in range(iters):
        e=err(q)
        if np.linalg.norm(e)<1e-4: break
        J=np.zeros((9,len(joints)))
        for i,j in enumerate(joints):
            qq=dict(q); qq[j]+=1e-4; J[:,i]=(err(qq)-e)/1e-4
        dq = -np.linalg.solve(J.T@J+3e-3*np.eye(len(joints)), J.T@e)
        dq = np.clip(dq,-0.2,0.2)
        for i,j in enumerate(joints):
            lo,hi=kin.limits[j]; q[j]=float(np.clip(q[j]+dq[i], lo+margin, hi-margin))
    T = kin.fk(q, link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
    return q, np.linalg.norm(p_t-p)
lm0 = obs["perceived_objects"]["bedding_landmarks"]
p0={}; R0={}
for s in ["left","right"]:
    p0[s]=kin.position(q0,f"{s}_thumb_DP",PAD_POINT["thumb"]); R0[s]=kin.fk(q0,f"{s}_thumb_DP")[:3,:3]
def solve(dp, qstart, w=0.15):
    tgt={}; qc=dict(qstart)
    for s in ["left","right"]:
        qs,err=ik_frame(qc, f"{s}_thumb_DP", PAD_POINT["thumb"], p0[s]+np.array(dp), R0[s][:,0], R0[s][:,1], ARM_JOINTS[s], w_rot=w)
        print(s, dp, "err", round(err,4))
        for j in ARM_JOINTS[s]: tgt[j]=qs[j]; qc[j]=qs[j]
    return tgt, qc
t1,qa=solve([0,0.10,0.10], q0)
t2,qb=solve([0,0.33,0.06], qa)
keys=["cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_bottom_2","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_head_xneg"]
def rep(o, tag):
    lm=o["perceived_objects"]["bedding_landmarks"]
    print(tag, "wd", o.get("watchdog",{}).get("stopped"), o.get("watchdog",{}).get("reason_state",{}).get("largest_cover_point_move_mm"))
    for k in keys: print("  ",k, np.round(lm[k],3), "d", np.round(np.array(lm[k])-np.array(lm0[k]),3))
o=robot.move_joints(t1, 1.5, intent="carry the cover's top layer, which hangs over the fingers, up and toward the bed to start folding it back over the bedding", expect="the cover's top-layer open edge rises and moves toward the head end with the hands; the duvet and the cover's bottom layer stay roughly in place")
rep(o,"m1")
if not o.get("watchdog",{}).get("stopped"):
    o=robot.move_joints(t2, 2.0, intent="continue carrying the cover's top-layer edge forward over the top of the bedding", expect="the top-layer open edge moves about 25 cm toward the head end, folding over on top; the duvet stays")
    rep(o,"m2")
q=o["joint_pos"]
for s in ["left","right"]:
    print(s,"thumb pad",kin.position(q,f"{s}_thumb_DP",PAD_POINT["thumb"]), "mrp tips", [np.round(kin.position(q,f"{s}_{f}_DP",(0.03,0,0)),3) for f in ["middle","ring"]])
print("lag", o["right_finger_lag_rad"])

