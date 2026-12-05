from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def unit(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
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
ax=unit([0,1,-0.1]); ay=unit([0,-0.1,-1.0])
lm = obs["perceived_objects"]["bedding_landmarks"]
fingers={}
for s in ["left","right"]:
    fingers.update({f"{s}_index_MCP_FE":0.4, f"{s}_index_PIP":0.7, f"{s}_index_DIP":0.1})
    for f in ["middle","ring","pinky"]:
        fingers.update({f"{s}_{f}_MCP_FE":0.0, f"{s}_{f}_PIP":0.0, f"{s}_{f}_DIP":0.0})
xs={"right":lm["cover_opening_top_3"][0], "left":lm["cover_opening_top_1"][0]}
zt={"right":lm["cover_opening_top_3"][2]-0.022, "left":lm["cover_opening_top_1"][2]-0.022}
print("x",xs,"zthumb",zt)
def solve(y, dz, qstart):
    tgt={}; qc=dict(qstart); qc.update(fingers)
    for s in ["left","right"]:
        p=np.array([xs[s], y, zt[s]+dz])
        qs,err=ik_frame(qc, f"{s}_thumb_DP", PAD_POINT["thumb"], p, ax, ay, ARM_JOINTS[s])
        assert err<0.004, (s,y,err)
        for j in ARM_JOINTS[s]: tgt[j]=qs[j]; qc[j]=qs[j]
    tgt.update(fingers)
    return tgt, qc
t1,qa = solve(-1.20, 0.13, q0)
t2,qb = solve(-1.16, 0.0, qa)
print("t1",{k:round(v,2) for k,v in t1.items() if 'arm' in k or 'shoulder' in k or 'elbow' in k or 'wrist' in k})
o = robot.move_joints(t1, 2.0, intent="lift both hands up and back away from the bedding and reshape fingers into an open thumb-over-index pinch", expect="hands rise and move toward the robot; no cloth moves")
print("wd1", o.get("watchdog"))
o = robot.move_joints(t2, 1.5, intent="lower both open pinches to just in front of the cover's open foot edge, at duvet height, without touching", expect="hands stop about 5 cm in front of the cloth edge; no cloth moves")
print("wd2", o.get("watchdog"))
q=o["joint_pos"]
for s in ["left","right"]:
    print(s,"thumb pad", kin.position(q,f"{s}_thumb_DP",PAD_POINT["thumb"]), "index pad", kin.position(q,f"{s}_index_DP",PAD_POINT["index"]), "target", xs[s], -1.16, zt[s])
lm2=o["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
    print(k, np.round(lm2[k],3), "moved", np.round(np.array(lm2[k])-np.array(lm[k]),3))
print("lag", o["right_finger_lag_rad"])

