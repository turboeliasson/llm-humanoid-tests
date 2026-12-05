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
side="right"
p_in=np.array([0.48,-1.06,0.668])
q,perr,cx,cy = ik_frame(q0, f"{side}_thumb_DP", PAD_POINT["thumb"], p_in, ax, ay, ARM_JOINTS[side])
q[f"{side}_index_MCP_FE"]=0.4; q[f"{side}_index_PIP"]=0.7; q[f"{side}_index_DIP"]=0.1
res=[]
for m in [0.0,0.3,0.6,1.0,1.4]:
    for pip in [0.0,0.8,1.6]:
        for dip in [0.0,1.2]:
            qq=dict(q)
            for f in ["middle","ring","pinky"]:
                qq[f"{side}_{f}_MCP_FE"]=m; qq[f"{side}_{f}_PIP"]=pip; qq[f"{side}_{f}_DIP"]=dip
            worst=-9
            for f in ["middle","ring","pinky"]:
                for s in ["PP","MP","DP"]:
                    for o in (0,0.015,0.03):
                        p=kin.position(qq,f"{side}_{f}_{s}",(o,0,0))
                        if p[2]<0.71: worst=max(worst,p[1])
            res.append((round(worst,3),m,pip,dip))
res.sort()
print(res[:6])
# index links
for s in ["PP","MP","DP"]:
    for o in (0,0.015,0.03):
        print("index",s,o,kin.position(q,f"{side}_index_{s}",(o,0,0)))
print("thumb tip", kin.position(q,f"{side}_thumb_DP",(0.035,0,0)), kin.position(q,f"{side}_thumb_PP",(0,0,0)))
st = jev.ask(obs, {"foot_support": ("noul", "Does the duvet cover's foot-end edge (the open edge, about 10 cm past the end of the mattress) lie flat on some solid surface rather than hanging down off the bed?"),
                    "gap": ("noul", "At the cover's open foot edge, is there a visible gap between the cover's top layer and the duvet inside?")})
print(st)

