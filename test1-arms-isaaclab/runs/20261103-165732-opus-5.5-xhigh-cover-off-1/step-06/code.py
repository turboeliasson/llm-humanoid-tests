from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def unit(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
def ik_frame(q0, link, offset, p_t, ax_t, ay_t, joints, w_rot=0.3, iters=200, margin=0.15):
    q = dict(q0)
    for it in range(iters):
        T = kin.fk(q, link); R=T[:3,:3]
        p = T[:3,:3]@np.array(offset)+T[:3,3]
        e = np.concatenate([p_t-p, w_rot*np.cross(R[:,0],ax_t), w_rot*np.cross(R[:,1],ay_t)])
        if np.linalg.norm(e)<1e-4: break
        J=np.zeros((9,len(joints)))
        for i,j in enumerate(joints):
            qq=dict(q); qq[j]+=1e-4
            T2=kin.fk(qq,link); R2=T2[:3,:3]; p2=R2@np.array(offset)+T2[:3,3]
            e2=np.concatenate([p_t-p2, w_rot*np.cross(R2[:,0],ax_t), w_rot*np.cross(R2[:,1],ay_t)])
            J[:,i]=(e2-e)/1e-4
        dq = -np.linalg.solve(J.T@J+1e-3*np.eye(len(joints)), J.T@e)
        for i,j in enumerate(joints):
            lo,hi=kin.limits[j]; q[j]=float(np.clip(q[j]+dq[i], lo+margin, hi-margin))
    T = kin.fk(q, link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
    return q, np.linalg.norm(p_t-p), R[:,0]@ax_t, R[:,1]@ay_t
side="right"
joints = ARM_JOINTS[side]
p_t = np.array([0.48,-1.13,0.672])
q,perr,cx,cy = ik_frame(q0, "right_thumb_DP", PAD_POINT["thumb"], p_t, unit([0,1,-0.15]), unit([0,0.15,1]), joints)
print("perr",perr,"cos",cx,cy)
print({j: round(q[j],3) for j in joints})
links = ["right_wrist_yaw_link","right_hand_C_MC"]+[f"right_{f}_{s}" for f in ["index","middle","ring","pinky"] for s in ["PP","MP","DP"]]+["right_thumb_MC","right_thumb_PP","right_thumb_DP"]
for l in links:
    print(l, kin.position(q,l,(0,0,0)), kin.position(q,l,(0.03,0,0)))
print("thumb pad", kin.position(q,"right_thumb_DP",PAD_POINT["thumb"]), "index pad", kin.position(q,"right_index_DP",PAD_POINT["index"]))
print("elbow", kin.position(q,"right_elbow_link",(0,0,0)))

