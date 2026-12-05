from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
TIP=(0.02,0,0)
def tip(q, s): return np.array(kin.position(q, f"{s}_thumb_DP", TIP))
def Rh(q, s): return kin.fk(q, f"{s}_hand_C_MC")[:3,:3]
def ik_tip(q_init, s, p_t, z_t, x_t, wrot=0.3, iters=400, damp=0.05, margin=0.15):
    joints = ARM_JOINTS[s]; q = dict(q_init)
    for it in range(iters):
        p = tip(q, s); R = Rh(q, s)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.0015 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2 = tip(qq, s); R2 = Rh(qq, s); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    return q, np.linalg.norm(np.array(p_t)-tip(q, s))
opn = {}
for s in ["left","right"]:
    opn.update({HAND_JOINTS[s]["index"][0]: 0.5, HAND_JOINTS[s]["index"][2]: 0.3, HAND_JOINTS[s]["thumb"][0]: 1.3})
r = robot.move_joints(opn, 0.8, intent="Open both pinches.", expect="nothing pinched; cloth moves less than 2 cm")
print("open wd", r.get("watchdog"))
q1 = dict(r["joint_pos"])
tA = {}; tB = {}
for s in ["left","right"]:
    R0 = Rh(q1, s); p = tip(q1, s)
    qa, ea = ik_tip(q1, s, p + np.array([0,-0.005,-0.06]), R0[:,2], R0[:,0])
    qb, eb = ik_tip(qa, s, p + np.array([0,-0.14,-0.06]), R0[:,2], R0[:,0])
    tA.update({j: qa[j] for j in ARM_JOINTS[s]}); tB.update({j: qb[j] for j in ARM_JOINTS[s]})
r = robot.move_joints(tA, 1.2, intent="Lower both open hands 6 cm inside the cover's opening so the lifted cloth slides off them.", expect="the cover's bottom and top edges drop back down; cloth points may move up to 8 cm downward")
print("down wd", r.get("watchdog"))
r = robot.move_joints(tB, 1.5, intent="Pull both hands 14 cm straight back out of the cover's opening.", expect="cloth settles back; nothing is dragged toward the robot by more than 2 cm")
print("back wd", r.get("watchdog"))
lm = r["perceived_objects"]["bedding_landmarks"]
for k,v in lm.items(): print(k, np.round(v,3))
print(r["perceived_objects"]["bedding_extent"])
for s in ["left","right"]: print(s, "thumb tip", np.round(tip(r["joint_pos"], s),3))

