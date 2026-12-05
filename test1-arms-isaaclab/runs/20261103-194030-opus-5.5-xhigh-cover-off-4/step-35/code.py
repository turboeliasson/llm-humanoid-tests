from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
side="right"; H = HAND_JOINTS[side]
opn = {H["index"][0]: 0.55, H["index"][2]: 0.3, H["index"][3]: 0.15, H["thumb"][0]: 1.6}
r = robot.move_joints(opn, 0.8, intent="Open the right thumb-index pinch.", expect="nothing moves")
print("wd", r.get("watchdog"))
q0 = dict(r["joint_pos"])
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
base = r["base_pose_xyzw"]
tg = {}
for s, dx in [("left", -0.15), ("right", 0.15)]:
    pt = np.array([base[0]+dx, base[1]+0.17, 0.70])
    q, e = ik6(q0, s, pt, (0,0.3,-1), (0,1,0.3), ARM_JOINTS[s], PALM_POINT[s])
    tg.update({j: q[j] for j in ARM_JOINTS[s]})
r = robot.move_joints(tg, 1.5, intent="Pull both hands back toward the body, clear of the bedding.", expect="nothing on the bed moves; hands touch nothing")
print("wd", r.get("watchdog"))
r = robot.walk_to(0.23, -1.50, yaw=np.pi/2, duration=2.0)
print("base", r["base_pose_xyzw"])
jp = r["joint_pos"]
print("knees", [np.round(kin.position(jp, f"{s}_knee_link"),3) for s in ["left","right"]])
lm = r["perceived_objects"]["bedding_landmarks"]
for k,v in lm.items(): print(k, np.round(v,3))
print(r["perceived_objects"]["bedding_extent"])

