from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"])
np.set_printoptions(precision=3, suppress=True)
AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233]); D_H = np.array([0.4944,0.0898,-0.8646])
cube = np.array([-0.061,-0.150,1.059])
def setf(q, kw):
    qq = dict(q)
    for k,v in kw.items(): qq["right_"+k] = v
    return qq
FING_CONTACT = dict(thumb_CMC_FE=1.82, thumb_CMC_AA=0.14, thumb_MCP_FE=-0.49, thumb_MCP_AA=0.07, thumb_IP=0.03, index_MCP_FE=0.59, index_MCP_AA=0.29, index_PIP=0.55, index_DIP=0.03)
FING_OPEN = dict(FING_CONTACT, index_MCP_FE=0.30)
OTHER = {
 "cur": {},
 "ringlike": dict(middle_MCP_FE=0.1, middle_PIP=1.55, middle_DIP=1.2),
 "tight": dict(middle_MCP_FE=0.1, middle_PIP=1.70, middle_DIP=1.35, ring_PIP=1.70, ring_DIP=1.35, pinky_PIP=1.70, pinky_DIP=1.35),
 "straight": dict(middle_MCP_FE=0.0, middle_PIP=0.15, middle_DIP=0.1, ring_MCP_FE=0.0, ring_PIP=0.15, ring_DIP=0.1, pinky_MCP_FE=0.0, pinky_PIP=0.15, pinky_DIP=0.1, pinky_CMC=0.0),
}
def sdf_box(P, c, h=0.025):
    d = np.abs(P-c)-h; return np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)
def samples(q):
    S={}
    for f in ["index","middle","ring","pinky"]:
        ls=[f"right_{f}_MCP_VL",f"right_{f}_MP",f"right_{f}_DP"]
        P=[kin.fk(q,l)[:3,3] for l in ls]; Tl=kin.fk(q,ls[-1]); P.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3])
        S[f]=np.array([P[i]+(P[i+1]-P[i])*t for i in range(3) for t in np.linspace(0,1,6)])
    ls=["right_thumb_MC","right_thumb_MCP_VL","right_thumb_DP"]
    P=[kin.fk(q,l)[:3,3] for l in ls]; Tl=kin.fk(q,ls[-1]); P.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3])
    S["thumb"]=np.array([P[i]+(P[i+1]-P[i])*t for i in range(3) for t in np.linspace(0,1,6)])
    Th=kin.fk(q,"right_hand_C_MC"); S["palm"]=np.array([Th[:3,:3]@np.array([0.02,y,z])+Th[:3,3] for y in [-0.04,0,0.03] for z in [0.0,0.04,0.08]])
    S["wrist"]=np.array([kin.fk(q,"right_wrist_yaw_link")[:3,3], kin.fk(q,"right_wrist_pitch_link")[:3,3], kin.fk(q,"right_elbow_link")[:3,3]])
    return S
SHZ = kin.position(q0,"right_shoulder_pitch_link",(0,0,0))[2]
def make_resid(qbase):
    def resid(x, pt, xprev, wprev):
        qq = dict(qbase)
        for k,j in enumerate(AJ): qq[j]=x[k]
        T = kin.fk(qq,"right_hand_C_MC"); Rh=T[:3,:3]
        pm = T[:3,3]+Rh@MID_H; dw = Rh@D_H
        r = [30*(pm-pt), [3*dw[2], 3*dw[1]]]
        S = samples(qq); allp = np.vstack(list(S.values()))
        r.append(30*np.maximum(0, 1.047 - allp[:,2]))
        ez = kin.fk(qq,"right_elbow_link")[2,3]
        r.append([10*max(0, ez-(SHZ-0.08))])
        m=[]
        for k,j in enumerate(AJ):
            lo,hi = kin.limits[j]; m += [max(0,(lo+0.2)-x[k]), max(0,x[k]-(hi-0.2))]
        r.append(5*np.array(m))
        r.append(0.03*np.array([x[1], 0.5*x[2], x[5], x[6]]))
        r.append(wprev*(x-xprev))
        return np.concatenate([np.atleast_1d(a) for a in r])
    return resid
def solve(resid, pt, x0, wprev=0.02, iters=40):
    x = x0.copy(); lam=1e-3
    for it in range(iters):
        r = resid(x,pt,x0,wprev); J=np.zeros((len(r),7))
        for k in range(7):
            xx=x.copy(); xx[k]+=1e-4; J[:,k]=(resid(xx,pt,x0,wprev)-r)/1e-4
        dx = np.clip(np.linalg.solve(J.T@J+lam*np.eye(7), -J.T@r),-0.15,0.15)
        xn = np.array([np.clip(x[k]+dx[k],*kin.limits[j]) for k,j in enumerate(AJ)])
        if np.sum(resid(xn,pt,x0,wprev)**2) < np.sum(r**2): x=xn; lam*=0.5
        else: lam*=4
        if np.linalg.norm(dx)<1e-5: break
    return x
# finger option check at old GRASP solution
xg_old = np.array([-1.5405,-0.2641,0.5152,1.4704,-0.8918,0.0096,0.191])
for nm, oth in OTHER.items():
    qq = setf(q0, dict(FING_OPEN, **oth))
    for k,j in enumerate(AJ): qq[j]=xg_old[k]
    S = samples(qq)
    print(nm, {k: round(float(np.min(sdf_box(v,cube))),4) for k,v in S.items()}, "minz %.4f"%np.vstack(list(S.values()))[:,2].min())
print("time", time.time()-t0)

