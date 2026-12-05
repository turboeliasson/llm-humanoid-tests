from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"])
np.set_printoptions(precision=3, suppress=True)
AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233]); D_H = np.array([0.4944,0.0898,-0.8646])
cubes = [np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(5)]
cube = np.mean(cubes,axis=0); print("cube", cube)
def setf(q, kw):
    qq = dict(q)
    for k,v in kw.items(): qq["right_"+k] = v
    return qq
STRAIGHT = dict(middle_MCP_FE=0.0, middle_PIP=0.15, middle_DIP=0.1, ring_MCP_FE=0.0, ring_PIP=0.15, ring_DIP=0.1, pinky_MCP_FE=0.0, pinky_PIP=0.15, pinky_DIP=0.1, pinky_CMC=0.0)
FING_CONTACT = dict(thumb_CMC_FE=1.82, thumb_CMC_AA=0.14, thumb_MCP_FE=-0.49, thumb_MCP_AA=0.07, thumb_IP=0.03, index_MCP_FE=0.59, index_MCP_AA=0.29, index_PIP=0.55, index_DIP=0.03, **STRAIGHT)
FING_OPEN = dict(FING_CONTACT, index_MCP_FE=0.30)
def sdf_box(P, c, h=0.025):
    d = np.abs(P-c)-h; return np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)
def samples(q):
    S={}
    for f in ["index","middle","ring","pinky"]:
        ls=[f"right_{f}_MCP_VL",f"right_{f}_MP",f"right_{f}_DP"]
        P=[kin.fk(q,l)[:3,3] for l in ls]; Tl=kin.fk(q,ls[-1]); P.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3])
        S[f]=np.array([P[i]+(P[i+1]-P[i])*t for i in range(3) for t in np.linspace(0,1,4)])
    ls=["right_thumb_MC","right_thumb_MCP_VL","right_thumb_DP"]
    P=[kin.fk(q,l)[:3,3] for l in ls]; Tl=kin.fk(q,ls[-1]); P.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3])
    S["thumb"]=np.array([P[i]+(P[i+1]-P[i])*t for i in range(3) for t in np.linspace(0,1,4)])
    Th=kin.fk(q,"right_hand_C_MC"); S["palm"]=np.array([Th[:3,:3]@np.array([0.02,y,z])+Th[:3,3] for y in [-0.04,0,0.03] for z in [0.0,0.04,0.08]])
    S["wrist"]=np.array([kin.fk(q,"right_wrist_yaw_link")[:3,3], kin.fk(q,"right_wrist_pitch_link")[:3,3], kin.fk(q,"right_elbow_link")[:3,3]])
    return S
SHZ = kin.position(q0,"right_shoulder_pitch_link",(0,0,0))[2]
QB_OPEN = setf(q0, FING_OPEN); QB_CON = setf(q0, FING_CONTACT)
def resid(x, pt, xprev, wprev, qbase=QB_CON):
    qq = dict(qbase)
    for k,j in enumerate(AJ): qq[j]=x[k]
    T = kin.fk(qq,"right_hand_C_MC"); Rh=T[:3,:3]
    pm = T[:3,3]+Rh@MID_H; dw = Rh@D_H
    r = [30*(pm-pt), [3*dw[2], 3*dw[1]]]
    allp = np.vstack(list(samples(qq).values()))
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
def solve(pt, x0, wprev=0.02, iters=40):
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
def qof(x, qbase):
    qq=dict(qbase)
    for k,j in enumerate(AJ): qq[j]=x[k]
    return qq
G = np.array([cube[0]-0.006, cube[1], 1.06])
x = solve(G, np.array([-1.3556,-0.488,0.4197,1.2153,-0.7008,-0.0769,0.2782]), wprev=0.0, iters=80)
sol = {"GRASP": x.copy()}
for nm,dz in [("D1",0.035),("HOVER",0.07),("PRE",0.12)]:
    x = solve(G+[0,0,dz], x); sol[nm]=x.copy()
pre = G+[0,0,0.12]; raised = np.array([-0.28,-0.20,1.24])
for i,t in enumerate([0.25,0.5,0.75,1.0]):
    x = solve(pre+(raised-pre)*t, x); sol[f"R{i+1}"]=x.copy()
x = sol["GRASP"].copy()
for nm,dz in [("L1",0.02),("L2",0.06),("L3",0.10),("LIFT",0.13)]:
    x = solve(G+[0,0,dz], x); sol[nm]=x.copy()
order = ["R4","R3","R2","R1","PRE","HOVER","D1","GRASP","L1","L2","L3","LIFT"]
for nm in order:
    x = sol[nm]; qb = QB_CON if nm.startswith("L") else QB_OPEN
    qq = qof(x,qb); S = samples(qq); allp=np.vstack(list(S.values()))
    T = kin.fk(qof(x,QB_CON),"right_hand_C_MC"); pm=T[:3,3]+T[:3,:3]@MID_H; dw=T[:3,:3]@D_H
    marg = min(min(x[k]-kin.limits[j][0], kin.limits[j][1]-x[k]) for k,j in enumerate(AJ))
    sd = {k: round(float(np.min(sdf_box(v,cube))),3) for k,v in S.items() if k!="wrist"}
    print(f"{nm:5s} pinch {np.round(pm,3)} d {np.round(dw,2)} minz {allp[:,2].min():.3f} marg {marg:.2f} elbow {np.round(kin.fk(qq,'right_elbow_link')[:3,3],3)} sdf {sd}")
    print(f'  "{nm}": {list(np.round(x,4))},')
# transit start -> R4 check (arm only, current fingers)
xs = np.array([q0[j] for j in AJ]); worst=9; wsdf=9
for t in np.linspace(0,1,26):
    qq = qof(xs+(sol["R4"]-xs)*t, q0); allp=np.vstack(list(samples(qq).values()))
    over = allp[(allp[:,0]>-0.23)]
    if len(over): worst=min(worst, over[:,2].min())
    wsdf=min(wsdf, np.min(sdf_box(allp,cube)))
print("start->R4: min z of points beyond x>-0.23:", worst, " min cube sdf", wsdf, "max x", )
qq = qof(sol["R4"], q0); allp=np.vstack(list(samples(qq).values())); print("R4 cur fingers: max x %.3f min z %.3f"%(allp[:,0].max(), allp[:,2].min()))
qq = qof(sol["R4"], QB_OPEN); allp=np.vstack(list(samples(qq).values())); print("R4 open fingers: max x %.3f min z %.3f"%(allp[:,0].max(), allp[:,2].min()))
SH = kin.position(q0,"right_shoulder_pitch_link",(0,0,0)); print("shoulder", SH)
print("time", time.time()-t0)

