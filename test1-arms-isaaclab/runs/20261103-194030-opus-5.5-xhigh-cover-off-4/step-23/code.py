from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
KN = {"right": (0.0, 0.0, 0.096), "left": (0.0, 0.0, 0.096)}
def hand_pose(q, side, off):
    T = kin.fk(q, f"{side}_hand_C_MC")
    return T[:3,:3] @ np.array(off) + T[:3,3], T[:3,:3]
def ik6(q_init, side, p_t, z_t, x_t, joints, off, wrot=0.3, iters=400, damp=0.05, margin=0.15):
    q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p, R = hand_pose(q, side, off)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.002 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2, R2 = hand_pose(qq, side, off); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    p, R = hand_pose(q, side, off)
    return q, np.linalg.norm(np.array(p_t)-p), np.degrees(np.arccos(np.clip(np.dot(R[:,2], z_t),-1,1))), np.degrees(np.arccos(np.clip(np.dot(R[:,0], x_t),-1,1)))
for by in [-1.42, -1.36, -1.32]:
    kin.set_base([0.23, by, 0.66, 0, 0, 0.70711, 0.70711])
    for side, px in [("right", 0.56), ("left", -0.10)]:
        for zk in [0.42, 0.45, 0.48]:
            for tilt in [0.0, 0.25]:
                f = (0, tilt, -1); n = (0, 1, tilt)
                q, ep, ez, ex = ik6(q0, side, (px, -1.14, zk), f, n, ARM_JOINTS[side], KN[side])
                marg = min(min(q[j]-kin.limits[j][0], kin.limits[j][1]-q[j]) for j in ARM_JOINTS[side])
                print(f"by {by} {side} zk {zk} tilt {tilt}: perr {ep:.3f} zerr {ez:.0f} xerr {ex:.0f} minmargin {marg:.2f}")
kin.set_base(obs["base_pose_xyzw"])

