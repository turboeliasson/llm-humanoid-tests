from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def hand_pose(q, side):
    T = kin.fk(q, f"{side}_hand_C_MC")
    p = T[:3,:3] @ np.array(PALM_POINT[side]) + T[:3,3]
    return p, T[:3,:3]
def ik6(q_init, side, p_t, z_t, x_t, joints, wrot=0.3, iters=200, damp=0.05, margin=0.15):
    q = dict(q_init)
    z_t = np.array(z_t)/np.linalg.norm(z_t); x_t = np.array(x_t) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    lim = {j: kin.limits[j] for j in joints}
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
            # rotation derivative approx
            dR = R2 @ R.T
            w = np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/dq
            J[3:,k] = wrot*w
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = lim[j]
            q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    p, R = hand_pose(q, side)
    return q, np.linalg.norm(np.array(p_t)-p), np.degrees(np.arccos(np.clip(np.dot(R[:,2], z_t),-1,1))), np.degrees(np.arccos(np.clip(np.dot(R[:,0], x_t),-1,1)))
for base_y in [-1.42, -1.32]:
    kin.set_base([0.23, base_y, 0.66], [0,0,0.70711,0.70711]) if True else None
    for side, px in [("right", 0.58), ("left", -0.13)]:
        for z_t, x_t, lab in [((0,1,0),(0,0,1),"horiz"), ((0,0.94,-0.34),(0,0.34,0.94),"tilt20dn"), ((0,0.94,0.34),(0,-0.34,0.94),"tilt20up")]:
            for pz in [0.47, 0.52]:
                q, ep, ez, ex = ik6(q0, side, (px, -1.08, pz), z_t, x_t, ARM_JOINTS[side])
                el = kin.position(q, f"{side}_elbow_link") if True else None
                print(f"base_y {base_y} {side} {lab} z{pz}: perr {ep:.3f} zerr {ez:.0f}deg xerr {ex:.0f}deg elbow {np.round(el,2)}", {j.split('_',1)[1][:12]: round(q[j],2) for j in ARM_JOINTS[side]})
print(inspect.signature(kin.set_base))

