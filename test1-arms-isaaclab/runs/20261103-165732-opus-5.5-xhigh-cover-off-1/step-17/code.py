from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q0=dict(obs["joint_pos"])
lm=obs["perceived_objects"]["bedding_landmarks"]
for k,v in lm.items():
    if 'foot' in k or 'opening' in k: print(k, np.round(v,3))
print(obs["perceived_objects"]["bedding_extent"])
qs={"duvet_part": ("choice","Where is the part of the duvet that is outside the cover's open end?",
      {"thighs":"it lies across the robot's thighs/lap","hanging":"it hangs down in front of the bed's foot end","on_bed":"it lies on the mattress","none":"no part of the duvet is outside the cover"}),
    "top_on_fingers": ("noul","Is the cover's top layer still draped over the robot's fingers?"),
    "duvet_above_cover": ("noul","Near the robot's hands, is the duvet's surface exposed on top (not covered by the cover's top layer)?")}
print(jev.ask(obs, qs))
# palm-down reach test with C_MC frame: x-axis=palm normal, z-axis=fingers
def ik_ax(q0, link, offset, p_t, axes, joints, w_rot=0.3, iters=300, margin=0.15):
    q=dict(q0)
    def err(q):
        T=kin.fk(q,link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
        e=[p_t-p]+[w_rot*(np.array(v)-R[:,i]) for i,v in axes.items()]
        return np.concatenate(e)
    for it in range(iters):
        e=err(q)
        if np.linalg.norm(e)<1e-4: break
        J=np.zeros((len(e),len(joints)))
        for i,j in enumerate(joints):
            qq=dict(q); qq[j]+=1e-4; J[:,i]=(err(qq)-e)/1e-4
        dq=-np.linalg.solve(J.T@J+3e-3*np.eye(len(joints)),J.T@e); dq=np.clip(dq,-0.2,0.2)
        for i,j in enumerate(joints):
            lo,hi=kin.limits[j]; q[j]=float(np.clip(q[j]+dq[i],lo+margin,hi-margin))
    T=kin.fk(q,link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
    return q, np.linalg.norm(p_t-p), [float(R[:,i]@np.array(v)) for i,v in axes.items()]
for s,x in [("right",0.45),("left",0.0)]:
    for y in [-1.30,-1.20,-1.10]:
        for name,axes in [("palmdown_fwd",{0:(0,0,-1),2:(0,1,0)}),("palmdown_side",{0:(0,0,-1),2:((-1 if s=="right" else 1),0,0)}),("palmback_down",{0:(0,-1,0),2:(0,0,-1)})]:
            qq,e,c=ik_ax(q0,f"{s}_hand_C_MC",PALM_CENTER,np.array([x,y,0.70]),axes,ARM_JOINTS[s])
            print(s,y,name,"err",round(e,3),"cos",np.round(c,2))

