from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def hand_pose(q, side):
    T = kin.fk(q, f"{side}_hand_C_MC")
    p = T[:3,:3] @ np.array(PALM_POINT[side]) + T[:3,3]
    return p, T[:3,:3]
def ik6(q_init, side, p_t, z_t, x_t, joints, wrot=0.3, iters=300, damp=0.05, margin=0.15):
    q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p, R = hand_pose(q, side)
        e_p = np.array(p_t) - p
        e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        e = np.concatenate([e_p, wrot*e_r])
        if np.linalg.norm(e_p) < 0.002 and np.linalg.norm(e_r) < 0.02: break
        J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            dq = 1e-4; qq = dict(q); qq[j] += dq
            p2, R2 = hand_pose(qq, side)
            J[:3,k] = (p2-p)/dq
            dR = R2 @ R.T
            J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/dq
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]
            q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    p, R = hand_pose(q, side)
    return q, np.linalg.norm(np.array(p_t)-p), np.degrees(np.arccos(np.clip(np.dot(R[:,2], z_t),-1,1))), np.degrees(np.arccos(np.clip(np.dot(R[:,0], x_t),-1,1)))
for by in [-1.42, -1.32]:
    kin.set_base([0.23, by, 0.66, 0, 0, 0.70711, 0.70711])
    for side, px in [("right", 0.58), ("left", -0.13)]:
        for f, lab in [((0,1,0),"fh"), ((0,0.87,-0.5),"f30dn"), ((0,0.71,-0.71),"f45dn")]:
            for nsgn in [-1, 1]:
                n = (nsgn,0,0)
                best = None
                for seed in range(3):
                    qs = dict(q0)
                    if seed==1:
                        for j in ARM_JOINTS[side]: qs[j] = 0.0
                    if seed==2:
                        for j,v in zip(ARM_JOINTS[side], [-0.5, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0]): qs[j] = v
                    q, ep, ez, ex = ik6(qs, side, (px, -1.10, 0.48), f, n, ARM_JOINTS[side])
                    sc = ep + 0.002*(ez+ex)
                    if best is None or sc < best[0]: best = (sc, q, ep, ez, ex)
                sc, q, ep, ez, ex = best
                print(f"by {by} {side} {lab} n{nsgn}: perr {ep:.3f} zerr {ez:.0f} xerr {ex:.0f}", {j.split('_',1)[1][:10]: round(q[j],2) for j in ARM_JOINTS[side]})
kin.set_base(obs["base_pose_xyzw"])

