from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
obs = robot.observe()
q0 = dict(obs["joint_pos"])
np.set_printoptions(precision=3, suppress=True)
AJ = ARM_JOINTS["right"]
PAD = np.array([0.013, 0.007, 0.0])
def setf(q, kw):
    qq = dict(q)
    for k,v in kw.items(): qq["right_"+k] = v
    return qq
FING_CONTACT = dict(thumb_CMC_FE=1.82, thumb_CMC_AA=0.14, thumb_MCP_FE=-0.49, thumb_MCP_AA=0.07, thumb_IP=0.03, index_MCP_FE=0.59, index_MCP_AA=0.29, index_PIP=0.55, index_DIP=0.03)
FING_OPEN = dict(FING_CONTACT, index_MCP_FE=0.30)
qc = setf(q0, FING_CONTACT)
T = kin.fk(qc,"right_hand_C_MC"); R=T[:3,:3]; p=T[:3,3]
pts={}
for f in ["thumb","index"]:
    Tl = kin.fk(qc, f"right_{f}_DP"); pts[f] = R.T@(Tl[:3,:3]@PAD+Tl[:3,3]-p)
mid_h = (pts["thumb"]+pts["index"])/2; d_h = pts["thumb"]-pts["index"]; d_h/=np.linalg.norm(d_h)
print("MID_H", list(np.round(mid_h,5)), "D_H", list(np.round(d_h,4)))
cubes = [np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(5)]
cube = np.mean(cubes,axis=0); print("cube avg", cube, "std", np.std(cubes,axis=0))
def tip_pts(q):
    out=[]
    for f in ["thumb","index","middle","ring","pinky"]:
        Tl = kin.fk(q, f"right_{f}_DP"); out.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3]); out.append(Tl[:3,3])
    for l in ["right_index_MP","right_index_PP","right_thumb_PP","right_hand_C_MC","right_wrist_yaw_link"]:
        out.append(kin.fk(q,l)[:3,3])
    return np.array(out)
def resid(x, q, pt, xprev, wprev):
    qq = dict(q)
    for k,j in enumerate(AJ): qq[j]=x[k]
    T = kin.fk(qq,"right_hand_C_MC"); Rh=T[:3,:3]
    pm = T[:3,3]+Rh@mid_h; dw = Rh@d_h
    r = [30*(pm-pt), [3*dw[2], 3*dw[1]]]
    r.append(30*np.maximum(0, 1.047 - tip_pts(qq)[:,2]))
    m=[]
    for k,j in enumerate(AJ):
        lo,hi = kin.limits[j]; m += [max(0,(lo+0.2)-x[k]), max(0,x[k]-(hi-0.2))]
    r.append(5*np.array(m))
    r.append(0.03*np.array([x[1], 0.5*x[2], x[5], x[6]]))
    r.append(wprev*(x-xprev))
    return np.concatenate([np.atleast_1d(a) for a in r])
def solve(q, pt, x0, wprev=0.02, iters=50):
    x = x0.copy(); lam=1e-3
    for it in range(iters):
        r = resid(x,q,pt,x0,wprev); J=np.zeros((len(r),7))
        for k in range(7):
            xx=x.copy(); xx[k]+=1e-4; J[:,k]=(resid(xx,q,pt,x0,wprev)-r)/1e-4
        dx = np.clip(np.linalg.solve(J.T@J+lam*np.eye(7), -J.T@r),-0.15,0.15)
        xn = np.array([np.clip(x[k]+dx[k],*kin.limits[j]) for k,j in enumerate(AJ)])
        if np.sum(resid(xn,q,pt,x0,wprev)**2) < np.sum(r**2): x=xn; lam*=0.5
        else: lam*=4
    return x
def pinch(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@mid_h, T[:3,:3]@d_h
def qof(x, fing):
    qq = setf(q0, fing)
    for k,j in enumerate(AJ): qq[j]=x[k]
    return qq
gx = cube[0]-0.006; gy = cube[1]; gz = 1.06
stages = [("PRE",0.12),("HOVER",0.07),("D1",0.035),("GRASP",0.0),("L1",0.02),("L2",0.06),("L3",0.10),("LIFT",0.13)]
x = np.array([-1.3556,-0.488,0.4197,1.2153,-0.7008,-0.0769,0.2782])
x = solve(qc, np.array([gx,gy,gz]), x, wprev=0.0, iters=80)
sol = {}
xg = x.copy()
for name, dz in stages[:4][::-1]:
    x = solve(qc, np.array([gx,gy,gz+dz]), x); sol[name]=x.copy()
x = xg.copy()
for name, dz in stages[4:]:
    x = solve(qc, np.array([gx,gy,gz+dz]), x); sol[name]=x.copy()
def sdf_box(P, c, h=0.025):
    d = np.abs(P-c)-h; return np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)
def finger_samples(q):
    S={}
    chains = {"index":["right_index_MCP_VL","right_index_MP","right_index_DP"], "thumb":["right_thumb_MC","right_thumb_MCP_VL","right_thumb_DP"]}
    for f,ls in chains.items():
        P=[kin.fk(q,l)[:3,3] for l in ls]; Tl=kin.fk(q,ls[-1]); P.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3])
        S[f]=np.array([P[i]+(P[i+1]-P[i])*t for i in range(len(P)-1) for t in np.linspace(0,1,6)])
    for f in ["middle","ring","pinky"]:
        Tl=kin.fk(q,f"right_{f}_DP"); S[f]=np.array([Tl[:3,3], Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3], kin.fk(q,f"right_{f}_MP")[:3,3]])
    Th=kin.fk(q,"right_hand_C_MC"); S["palm"]=np.array([Th[:3,:3]@np.array([0.02,y,z])+Th[:3,3] for y in [-0.04,0,0.03] for z in [0.02,0.06,0.09]])
    return S
for name,dz in stages:
    x = sol[name]
    fing = FING_OPEN if name in ["PRE","HOVER","D1","GRASP"] else FING_CONTACT
    qq = qof(x, fing)
    pm, dw = pinch(qof(x,FING_CONTACT))
    S = finger_samples(qq)
    sd = {k: round(float(np.min(sdf_box(v, cube))),4) for k,v in S.items()}
    tz = tip_pts(qq)[:,2].min()
    marg = min(min(x[k]-kin.limits[j][0], kin.limits[j][1]-x[k]) for k,j in enumerate(AJ))
    print(f"{name:6s} pinch {np.round(pm,4)} d {np.round(dw,3)} minz {tz:.4f} margin {marg:.2f} cube-sdf {sd}")
    print("   x", list(np.round(x,4)))
# start -> PRE joint interpolation clearance check
xs = np.array([q0[j] for j in AJ])
worst = 9
for t in np.linspace(0,1,21):
    xi = xs+(sol["PRE"]-xs)*t
    P = tip_pts(qof(xi, FING_OPEN))
    over = P[(P[:,0]>-0.23)&(np.abs(P[:,1])<0.45)]
    if len(over): worst = min(worst, over[:,2].min())
    S = finger_samples(qof(xi,FING_OPEN)); m = min(np.min(sdf_box(v,cube)) for v in S.values())
    if t in (0,0.25,0.5,0.75,1.0) or m<0.03: print(" t %.2f minz-over-table %.3f cube sdf %.3f hand %s"%(t, over[:,2].min() if len(over) else 9, m, np.round(hand_point({"joint_pos":qof(xi,FING_OPEN)},"right"),3)))
print("worst z over table on start->PRE", worst)

