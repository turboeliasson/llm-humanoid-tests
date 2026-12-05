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
    return q, np.linalg.norm(p_t-p), R[:,0]@ax_t, R[:,1]@ay_t
joints = ARM_JOINTS["right"]
p_t = np.array([0.48,-1.13,0.672])
best=None
for roll0 in [1.555-np.pi, -1.0, 0.0, 1.555+0.0]:
    qs=dict(q0); qs["right_wrist_roll_joint"]=roll0
    q,perr,cx,cy = ik_frame(qs, "right_thumb_DP", PAD_POINT["thumb"], p_t, unit([0,1,-0.15]), unit([0,0.15,1]), joints)
    print("roll0",round(roll0,2),"perr",round(perr,4),"cos",round(cx,3),round(cy,3), {j[6:]: round(q[j],2) for j in joints})
    if perr<0.005 and cx>0.95 and cy>0.95 and best is None: best=q
if best is not None:
    q=best
    links = ["right_wrist_yaw_link","right_hand_C_MC"]+[f"right_{f}_{s}" for f in ["index","middle","ring","pinky"] for s in ["PP","DP"]]+["right_thumb_PP","right_thumb_DP"]
    for l in links:
        print(l, kin.position(q,l,(0,0,0)), kin.position(q,l,(0.03,0,0)))
    print("thumb pad", kin.position(q,"right_thumb_DP",PAD_POINT["thumb"]), "index pad", kin.position(q,"right_index_DP",PAD_POINT["index"]))
    print("elbow", kin.position(q,"right_elbow_link",(0,0,0)))

