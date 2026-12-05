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
ax=unit([0,1,-0.1]); ay=unit([0,-0.1,-1.0])
lm = obs["perceived_objects"]["bedding_landmarks"]
for side, idx in [("right",3),("left",1)]:
    top=np.array(lm[f"cover_opening_top_{idx}"]); bot=np.array(lm[f"cover_opening_bottom_{idx}"])
    p_t=np.array([top[0], -1.13, 0.668])
    q,perr,cx,cy = ik_frame(q0, f"{side}_thumb_DP", PAD_POINT["thumb"], p_t, ax, ay, ARM_JOINTS[side])
    print(side, "perr",round(perr,4),"cos",round(cx,3),round(cy,3), {j: round(q[j],2) for j in ARM_JOINTS[side]})
    tp = kin.position(q,f"{side}_thumb_DP",PAD_POINT["thumb"])
    best=[]
    for m in np.arange(0.0,1.21,0.1):
        for pip in np.arange(0.0,1.01,0.1):
            qq=dict(q); qq[f"{side}_index_MCP_FE"]=m; qq[f"{side}_index_PIP"]=pip; qq[f"{side}_index_DIP"]=0.1
            ip=kin.position(qq,f"{side}_index_DP",PAD_POINT["index"])
            R=kin.fk(qq,f"{side}_index_DP")[:3,:3]
            d=ip-tp
            score=abs(d[2]+0.053)+0.5*abs(d[1]+0.005)+0.3*abs(R[2,0])
            best.append((score,round(m,2),round(pip,2),np.round(d,3),np.round(R[:,0],2),np.round(R[:,1],2)))
    best.sort(key=lambda t:t[0])
    for b in best[:3]: print(" idx cand", b)
    # check other fingers clearance in this pose with current curl
    for f in ["middle","ring","pinky"]:
        pts=[kin.position(q,f"{side}_{f}_{s}",(o,0,0)) for s in ["PP","MP","DP"] for o in (0,0.02)]
        pts=np.array(pts); print(" ",f,"max y",round(pts[:,1].max(),3),"min z",round(pts[:,2].min(),3))
    print(" C_MC", kin.position(q,f"{side}_hand_C_MC",(0,0,0)), "wrist", kin.position(q,f"{side}_wrist_yaw_link",(0,0,0)))

