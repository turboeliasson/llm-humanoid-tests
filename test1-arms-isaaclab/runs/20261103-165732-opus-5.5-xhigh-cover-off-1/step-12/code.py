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
lm0 = obs["perceived_objects"]["bedding_landmarks"]
tgt={}
for s in ["left","right"]:
    T=kin.fk(q0,f"{s}_thumb_DP"); p=kin.position(q0,f"{s}_thumb_DP",PAD_POINT["thumb"])
    qs,err=ik_frame(q0, f"{s}_thumb_DP", PAD_POINT["thumb"], p+np.array([0,0,0.09]), T[:3,0], T[:3,1], ARM_JOINTS[s])
    print(s, "ik err", round(err,4))
    for j in ARM_JOINTS[s]: tgt[j]=qs[j]
o = robot.move_joints(tgt, 1.5, intent="lift both hands straight up 9 cm, away from the hanging cover edge", expect="hands rise; the cover and duvet stay where they are and are not lifted")
print("wd", o.get("watchdog"))
lm1=o["perceived_objects"]["bedding_landmarks"]
mv=max(np.linalg.norm(np.array(lm1[k])-np.array(lm0[k])) for k in lm0)
print("max landmark move", round(mv,3))
if not o.get("watchdog",{}).get("stopped"):
    curl={}
    for s in ["left","right"]:
        curl.update({f"{s}_middle_MCP_FE":0.44, f"{s}_middle_PIP":1.38, f"{s}_middle_DIP":1.3,
                     f"{s}_ring_MCP_FE":0.12, f"{s}_ring_PIP":1.55, f"{s}_ring_DIP":1.2,
                     f"{s}_pinky_MCP_FE":0.09, f"{s}_pinky_PIP":1.52, f"{s}_pinky_DIP":1.2})
    o = robot.move_joints(curl, 1.0, intent="curl middle, ring and pinky fingers back toward the palm in the air", expect="only fingers move; no cloth touched")
    print("wd2", o.get("watchdog"))
lm2=o["perceived_objects"]["bedding_landmarks"]
for k,v in lm2.items(): print(k, np.round(v,3), "d", np.round(np.array(v)-np.array(lm0[k]),3))
q=o["joint_pos"]
for s in ["left","right"]:
    print(s, "thumb pad", kin.position(q,f"{s}_thumb_DP",PAD_POINT["thumb"]), [np.round(kin.position(q,f"{s}_{f}_DP",(0.03,0,0)),3) for f in ["index","middle","ring","pinky"]])
print("lag", o["right_finger_lag_rad"])

