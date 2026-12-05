from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
side="right"; H = HAND_JOINTS[side]
opn = {}
for f in ["index","middle","ring"]:
    opn.update({H[f][0]: 0.0, H[f][1]: 0.0, H[f][2]: 0.05, H[f][3]: 0.05})
opn.update({H["pinky"][0]: 0.05, H["pinky"][1]: 0.0, H["pinky"][2]: 0.0, H["pinky"][3]: 0.05, H["pinky"][4]: 0.05})
lm0 = obs["perceived_objects"]["bedding_landmarks"]
r = robot.move_joints(opn, 1.0, intent="Uncurl the right hand's fingers to release whatever cloth they lifted (the cover's bottom edge).",
                      expect="the cover's bottom layer edge drops back down 2-3 cm; nothing else moves")
print("watchdog", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
# move arm back 8 cm
import inspect
def hand_pose(q, side, off):
    T = kin.fk(q, f"{side}_hand_C_MC"); return T[:3,:3] @ np.array(off) + T[:3,3], T[:3,:3]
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
    return q, np.linalg.norm(np.array(p_t)-p)
q1 = dict(r["joint_pos"])
p, R = hand_pose(q1, side, (0.012,0,0.096))
qb, eb = ik6(q1, side, p + np.array([0,-0.08,0.02]), (0,0,-1), (0,1,0), ARM_JOINTS[side], (0.012,0,0.096))
r = robot.move_joints({j: qb[j] for j in ARM_JOINTS[side]}, 1.2, intent="Back the open right hand 8 cm away from the cloth.", expect="nothing moves; the hand is clear of the cloth")
print("watchdog", r.get("watchdog"))
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
for k in ["cover_corner_foot_xpos","duvet_corner_foot_xpos","cover_opening_top_4","cover_opening_bottom_4","cover_opening_bottom_3","cover_corner_foot_xneg","duvet_corner_foot_xneg","cover_opening_top_0","cover_opening_bottom_0"]:
    print(k, np.round(lm1[k],3))

