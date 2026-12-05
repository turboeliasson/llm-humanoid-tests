from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def hand_pose(q, side):
    T = kin.fk(q, f"{side}_hand_C_MC")
    return T[:3,:3] @ np.array(PALM_POINT[side]) + T[:3,3], T[:3,:3]
def ik6(q_init, side, p_t, z_t, x_t, joints, wrot=0.3, iters=300, damp=0.05, margin=0.15):
    q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p, R = hand_pose(q, side)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.002 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2, R2 = hand_pose(qq, side); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    p, R = hand_pose(q, side)
    return q, np.linalg.norm(np.array(p_t)-p), np.degrees(np.arccos(np.clip(np.dot(R[:,2], z_t),-1,1)))
targets = {}
for side in ["left","right"]:
    p, R = hand_pose(q0, side)
    print(side, "now palm pt", np.round(p,3), "fingers", np.round(R[:,2],2), "palm n", np.round(R[:,0],2))
    # target: fingers straight down, palm facing +y, 12 cm back, 8 cm down
    pt = p + np.array([0, -0.12, -0.08])
    q, ep, ez = ik6(q0, side, pt, (0,0.15,-1), (0,1,0), ARM_JOINTS[side])
    print(side, "retract target", np.round(pt,3), "err", round(ep,3), round(ez,1), {j.split('_',1)[1][:10]: round(q[j],2) for j in ARM_JOINTS[side]})
    targets.update({j: q[j] for j in ARM_JOINTS[side]})
print("TARGETS", {k: round(v,4) for k,v in targets.items()})
lm0 = obs["perceived_objects"]["bedding_landmarks"]
r = robot.move_joints(targets, 2.0, intent="Move both hands straight back from the cover's foot opening and slightly down so the lifted top edge of the cover slides off the thumbs and drops back onto the duvet.",
                      expect="the cover's top layer edge drops back down onto the duvet at the foot end; the duvet and the rest of the cover stay put; the hands touch nothing else")
print("watchdog", r.get("watchdog"))
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.01: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
for s in ["left","right"]:
    print(s, "palm pt", np.round(hand_pose(r["joint_pos"], s)[0],3))
print("lag", r["right_finger_lag_rad"])

