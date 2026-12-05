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
fing = dict(thumb_CMC_FE=1.82, thumb_CMC_AA=0.14, thumb_MCP_FE=-0.49, thumb_MCP_AA=0.07, thumb_IP=0.03, index_MCP_FE=0.59, index_MCP_AA=0.29, index_PIP=0.55, index_DIP=0.03)
qc = setf(q0, fing)
T = kin.fk(qc,"right_hand_C_MC"); R=T[:3,:3]; p=T[:3,3]
pts = {}
for f in ["thumb","index"]:
    Tl = kin.fk(qc, f"right_{f}_DP"); pts[f] = R.T@(Tl[:3,:3]@PAD+Tl[:3,3]-p)
mid_h = (pts["thumb"]+pts["index"])/2
d_h = pts["thumb"]-pts["index"]; print("contact gap", np.linalg.norm(d_h)); d_h/=np.linalg.norm(d_h)
e_h = mid_h - (mid_h@d_h)*d_h; e_h/=np.linalg.norm(e_h)
print("mid_h", mid_h, "d_h", d_h, "e_h", e_h)
def frame(d,e):
    d=d/np.linalg.norm(d); e=e-(e@d)*d; e/=np.linalg.norm(e); return np.column_stack([d,e,np.cross(d,e)])
Fh = frame(d_h,e_h)
def rotlog(Rm):
    c = np.clip((np.trace(Rm)-1)/2,-1,1); a = np.arccos(c)
    v = np.array([Rm[2,1]-Rm[1,2], Rm[0,2]-Rm[2,0], Rm[1,0]-Rm[0,1]])
    if a < 1e-6: return 0.5*v
    return a/(2*np.sin(a))*v
def pose(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@mid_h, T[:3,:3]
nom = dict(right_shoulder_pitch_joint=-0.5, right_shoulder_roll_joint=-0.2, right_shoulder_yaw_joint=0.0, right_elbow_joint=0.0, right_wrist_roll_joint=0.0, right_wrist_pitch_joint=0.0, right_wrist_yaw_joint=0.0)
def pose_ik(qs, pt, Rt, joints=AJ, iters=150, wrot=0.15, wpost=0.003):
    q = dict(qs)
    for it in range(iters):
        p, Rc = pose(q)
        e = np.concatenate([pt-p, wrot*rotlog(Rt@Rc.T)])
        J = np.zeros((6,len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j]+=1e-4
            p2,R2 = pose(qq)
            J[:3,k]=(p2-p)/1e-4; J[3:,k]=wrot*rotlog(R2@Rc.T)/1e-4
        post = np.array([nom.get(j,q[j])-q[j] for j in joints])
        A = np.vstack([J, np.sqrt(wpost)*np.eye(len(joints))]); b = np.concatenate([e, np.sqrt(wpost)*post])
        dq = np.linalg.solve(A.T@A + 1e-4*np.eye(len(joints)), A.T@b)
        dq = np.clip(dq,-0.2,0.2)
        for k,j in enumerate(joints):
            lo,hi = kin.limits[j]; q[j] = float(np.clip(q[j]+dq[k], lo+0.02, hi-0.02))
    p, Rc = pose(q)
    return q, np.linalg.norm(pt-p), np.degrees(np.linalg.norm(rotlog(Rt@Rc.T)))
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
target = np.array([cube[0], cube[1], 1.06])
t0=time.time()
seeds = {"cur": dict(qc), "roll0": dict(qc, right_wrist_roll_joint=0.0), "rollm15": dict(qc, right_wrist_roll_joint=-1.5)}
for beta in [0.0, 0.4]:
    for gam in [0.0, 0.25]:
        # d=-X, e=-Z base; gamma tilts pinch axis (index lower) by rotating about Y; beta rolls about X
        Rw = Rx(beta)@Ry(-gam)
        Fw = frame(Rw@np.array([-1,0,0.]), Rw@np.array([0,0,-1.]))
        Rt = Fw@Fh.T
        for sn, sq in seeds.items():
            q, pe, re = pose_ik(sq, target, Rt, iters=80)
            marg = min(min(q[j]-kin.limits[j][0], kin.limits[j][1]-q[j]) for j in AJ)
            print(f"beta {beta} gam {gam} seed {sn}: pos err {pe*1000:.1f} mm rot err {re:.1f} deg min margin {marg:.2f}", np.round([q[j] for j in AJ],2), "elbow", np.round(kin.position(q,"right_elbow_link",(0,0,0)),3))
print("time", time.time()-t0)

