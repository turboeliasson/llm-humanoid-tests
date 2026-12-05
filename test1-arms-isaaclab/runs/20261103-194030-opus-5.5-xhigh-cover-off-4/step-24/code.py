from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
KNP = (0.012, 0.0, 0.096)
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
    return q, np.linalg.norm(np.array(p_t)-p), np.degrees(np.arccos(np.clip(np.dot(R[:,2], z_t),-1,1)))
side = "right"; H = HAND_JOINTS[side]
hand_open = {}
for f in ["index","middle","ring"]:
    hand_open.update({H[f][0]: 0.0, H[f][1]: 0.0, H[f][2]: 0.05, H[f][3]: 0.05})
hand_open.update({H["pinky"][0]: 0.05, H["pinky"][1]: 0.0, H["pinky"][2]: 0.0, H["pinky"][3]: 0.05, H["pinky"][4]: 0.05})
hand_open.update({H["thumb"][0]: 1.4, H["thumb"][1]: 0.2, H["thumb"][2]: 0.9, H["thumb"][3]: 0.0, H["thumb"][4]: 0.3})
qa = dict(q0); qa.update(hand_open)
qA, eA, zA = ik6(qa, side, (0.56, -1.21, 0.48), (0,0,-1), (0,1,0), ARM_JOINTS[side], KNP)
qB, eB, zB = ik6(qA, side, (0.56, -1.135, 0.48), (0,0,-1), (0,1,0), ARM_JOINTS[side], KNP)
print("A err", round(eA,3), round(zA,1), "B err", round(eB,3), round(zB,1))
for lab, qq in [("A", qA), ("B", qB)]:
    for f in ["thumb","index","pinky"]:
        print(lab, f, "tip", np.round(kin.position(qq, f"right_{f}_DP", (0.03,0,0)),3))
    print(lab, "wrist", np.round(kin.position(qq, "right_wrist_yaw_link"),3), "elbow", np.round(kin.position(qq, "right_elbow_link"),3))
tA = {j: qA[j] for j in ARM_JOINTS[side]}; tA.update(hand_open)
tB = {j: qB[j] for j in ARM_JOINTS[side]}
lm0 = obs["perceived_objects"]["bedding_landmarks"]
r = robot.move_joints(tA, 2.0, intent="Lower the open right hand (fingers straight down, palm toward the bed, thumb tucked) to just in front of the duvet's hanging foot edge near the +x corner, 6 cm away from the cloth.",
                      expect="no cloth moves; the right hand does not touch the cover or duvet yet")
print("A watchdog", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(tB, 1.5, intent="Slide the open right hand 7 cm toward the bed so the palm is about 2 cm in front of the duvet's hanging foot face, knuckles near the duvet's lower edge.",
                      expect="the hand may lightly touch the hanging duvet; the cover and duvet barely move (under 2 cm)")
print("B watchdog", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
print("knuckle pt", np.round(hand_pose(r["joint_pos"], side, KNP)[0],3))
print("pads", {k: np.round(v,3) for k,v in finger_pads(r).items()})
print("ARM_B", {j: round(qB[j],4) for j in ARM_JOINTS[side]})

