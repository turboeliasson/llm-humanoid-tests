from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
TIP=(0.02,0,0)
def ptip(q, s, f): return np.array(kin.position(q, f"{s}_{f}_DP", TIP))
def Rh(q, s): return kin.fk(q, f"{s}_hand_C_MC")[:3,:3]
def ik_f(q_init, s, f, p_t, z_t, x_t, wrot=0.3, iters=400, damp=0.05, margin=0.15):
    joints = ARM_JOINTS[s]; q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p = ptip(q, s, f); R = Rh(q, s)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.0015 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2 = ptip(qq, s, f); R2 = Rh(qq, s); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    p = ptip(q, s, f); R = Rh(q, s)
    return q, np.linalg.norm(np.array(p_t)-p), np.degrees(np.arccos(np.clip(np.dot(R[:,2], z_t),-1,1)))
hand = {}
for s in ["left","right"]:
    H = HAND_JOINTS[s]
    hand.update(dict(zip(H["thumb"], [1.75, 0.1, -0.4, 0.06, 0.12])))
    hand.update(dict(zip(H["index"], [0.55, 0.25, 0.3, 0.15])))
    for f in ["middle","ring"]: hand.update(dict(zip(H[f], [0.1, 0.0, 0.1, 0.1])))
    hand.update(dict(zip(H["pinky"], [0.05, 0.1, 0.0, 0.1, 0.1])))
qh = dict(q0); qh.update(hand)
for s, x in [("left", 0.03), ("right", 0.43)]:
    for tilt in [0.0, 0.3]:
        f_dir = (0, np.cos(tilt), -np.sin(tilt)); n_dir = (0, -np.sin(tilt), -np.cos(tilt))
        qq = qh
        for lab, p in [("Q1",(x,-1.15,0.615)),("Q2",(x,-1.08,0.615)),("Q3",(x,-1.08,0.685))]:
            qq, e, ez = ik_f(qq, s, "index", p, f_dir, n_dir)
            th = ptip(qq, s, "thumb"); C = kin.position(qq, f"{s}_hand_C_MC"); mid = ptip(qq, s, "middle")
            print(f"{s} tilt{tilt} {lab}: err {e:.3f} ang {ez:.0f} index {np.round(ptip(qq,s,'index'),3)} thumb {np.round(th,3)} middle {np.round(mid,3)} C_MC {np.round(C,3)}")
        # closed index
        qc = dict(qq); 
        for j,v in zip(HAND_JOINTS[s]["index"], [1.1, 0.25, 0.62, 0.18]): qc[j]=v
        print("   closed: index", np.round(ptip(qc,s,'index'),3), "thumb", np.round(ptip(qc,s,'thumb'),3))

