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
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
VARS = AJ + ["waist_yaw_joint","waist_pitch_joint"]
VB = {j: kin.limits[j] for j in AJ}; VB["waist_yaw_joint"]=(-0.4,0.4); VB["waist_pitch_joint"]=(0.36,0.42)
def tip_pts(q):
    out=[]
    for f in ["thumb","index","middle","ring","pinky"]:
        Tl = kin.fk(q, f"right_{f}_DP"); out.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3]); out.append(Tl[:3,3])
    for l in ["right_index_MP","right_index_PP","right_thumb_PP","right_hand_C_MC","right_wrist_yaw_link"]:
        out.append(kin.fk(q,l)[:3,3])
    return np.array(out)
def resid(x, q, pt, wpos=30., wd=3., zmin=1.035+0.012):
    qq = dict(q); 
    for k,j in enumerate(VARS): qq[j]=x[k]
    T = kin.fk(qq,"right_hand_C_MC"); Rh=T[:3,:3]
    pm = T[:3,3]+Rh@mid_h; dw = Rh@d_h
    r = [wpos*(pm-pt), [wd*dw[2], wd*dw[1]]]
    tz = tip_pts(qq)[:,2]
    r.append(30*np.maximum(0, zmin - tz))
    m = []
    for k,j in enumerate(VARS):
        lo,hi = kin.limits[j]
        m += [max(0,(lo+0.17)-x[k]), max(0,x[k]-(hi-0.17))]
    r.append(5*np.array(m))
    # posture: mild preference: wrist pitch/yaw small, shoulder roll small, waist near start
    post = np.array([0.3*x[1], 0.3*x[2]*0.5, 0.2*x[5], 0.2*x[6], 1.0*x[7], 2.0*(x[8]-0.365)])
    r.append(0.1*post)
    return np.concatenate([np.atleast_1d(a) for a in r])
def solve(q, pt, x0=None, iters=60):
    x = np.array([q[j] for j in VARS]) if x0 is None else x0.copy()
    lam = 1e-3
    for it in range(iters):
        r = resid(x,q,pt); J = np.zeros((len(r),len(x)))
        for k in range(len(x)):
            xx=x.copy(); xx[k]+=1e-4; J[:,k]=(resid(xx,q,pt)-r)/1e-4
        dx = np.linalg.solve(J.T@J+lam*np.eye(len(x)), -J.T@r)
        dx = np.clip(dx,-0.15,0.15)
        xn = x+dx
        for k,j in enumerate(VARS): xn[k]=np.clip(xn[k],VB[j][0],VB[j][1])
        if np.sum(resid(xn,q,pt)**2) < np.sum(r**2): x=xn; lam*=0.5
        else: lam*=4
    return x
def report(tag, x, q, pt):
    qq = dict(q)
    for k,j in enumerate(VARS): qq[j]=x[k]
    T = kin.fk(qq,"right_hand_C_MC"); Rh=T[:3,:3]
    pm = T[:3,3]+Rh@mid_h; dw = Rh@d_h
    tz = tip_pts(qq)[:,2]
    marg = {j: round(min(x[k]-kin.limits[j][0], kin.limits[j][1]-x[k]),2) for k,j in enumerate(VARS)}
    print(tag, "pos err mm", np.round((pm-pt)*1000,1), "d", np.round(dw,3), "min tip z %.4f"%tz.min(), "x", np.round(x,3))
    print("   margins", marg, " elbow", np.round(kin.position(qq,"right_elbow_link",(0,0,0)),3), "palm normal", np.round(Rh[:,0],2), "fingers", np.round(Rh[:,2],2))
    return qq
t0=time.time()
grasp_pt = np.array([cube[0]-0.004, cube[1], 1.06])
seeds = []
s1 = np.array([-1.21,-0.47,0.59,0.75,-0.74,0.25,0.25,0.0,0.40])
x_g = solve(qc, grasp_pt, s1)
report("GRASP", x_g, qc, grasp_pt)
x_h = solve(qc, grasp_pt+np.array([0,0,0.07]), x_g)
report("HOVER", x_h, qc, grasp_pt+np.array([0,0,0.07]))
x_l = solve(qc, grasp_pt+np.array([0,0,0.13]), x_g)
report("LIFT", x_l, qc, grasp_pt+np.array([0,0,0.13]))
print("time", time.time()-t0)
print("XG", list(np.round(x_g,4))); print("XH", list(np.round(x_h,4))); print("XL", list(np.round(x_l,4)))

