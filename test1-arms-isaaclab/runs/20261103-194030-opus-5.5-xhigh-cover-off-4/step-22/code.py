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
    pt = p + np.array([0, -0.08, -0.10])
    q, ep, ez = ik6(q0, side, pt, (0,0.15,-1), (0,1,0), ARM_JOINTS[side])
    print(side, "target", np.round(pt,3), "err", round(ep,3), round(ez,1))
    targets.update({j: q[j] for j in ARM_JOINTS[side]})
    H = HAND_JOINTS[side]
    # retract thumb toward palm, index slightly extended
    targets.update({H["thumb"][0]: 0.6, H["thumb"][1]: 0.0, H["thumb"][2]: 0.0, H["thumb"][3]: 0.0, H["thumb"][4]: 0.2,
                    H["index"][0]: 0.3, H["index"][2]: 0.2, H["index"][3]: 0.1})
lm0 = obs["perceived_objects"]["bedding_landmarks"]
r = robot.move_joints(targets, 2.0, intent="Lower both hands 10 cm and pull them 8 cm back while folding the thumbs in, so the cover's top edge slips off the thumbs and lies back down on the duvet.",
                      expect="the cover's top layer edge drops down onto the duvet's foot end and stays there; the duvet does not move; afterwards the hands touch nothing")
print("watchdog", r.get("watchdog"))
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.01: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
for s in ["left","right"]:
    print(s, "palm pt", np.round(hand_pose(r["joint_pos"], s)[0],3), "thumb", r["bodies"][f"{s}_thumb_DP"], "index", r["bodies"][f"{s}_index_DP"])
print("lag", r["right_finger_lag_rad"])

