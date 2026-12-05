from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
TIP=(0.02,0,0)
def ptip(q, s, f): return np.array(kin.position(q, f"{s}_{f}_DP", TIP))
def Rh(q, s): return kin.fk(q, f"{s}_hand_C_MC")[:3,:3]
def ik_f(q_init, s, f, p_t, z_t, x_t, wrot=0.3, iters=300, damp=0.05, margin=0.15):
    joints = ARM_JOINTS[s]; q = dict(q_init)
    for it in range(iters):
        p = ptip(q, s, f); R = Rh(q, s)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.0012 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2 = ptip(qq, s, f); R2 = Rh(qq, s); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    return q, np.linalg.norm(np.array(p_t)-ptip(q, s, f))
s = "right"; H = HAND_JOINTS[s]
zt = np.array([0.124, 0.15, -0.981]); xt = np.array([-0.137, 0.982, 0.133])
x = 0.46
lm0 = obs["perceived_objects"]["bedding_landmarks"]; ex0 = obs["perceived_objects"]["bedding_extent"]
qt, e = ik_f(q0, s, "thumb", (x, -1.060, 0.549), zt, xt)
r = robot.move_joints({j: qt[j] for j in ARM_JOINTS[s]}, 0.5, intent="Back the right thumb off 8 mm from the cover's bottom layer.", expect="the bottom layer edge settles back; nothing else moves")
b3ref = np.array(r["perceived_objects"]["bedding_landmarks"]["cover_opening_bottom_3"])
print("backed: thumb", np.round(ptip(r['joint_pos'],s,'thumb'),3), "b3", np.round(b3ref,3))
y = -1.060; z = 0.549
while z < 0.598:
    z += 0.01
    qt, e = ik_f(qt, s, "thumb", (x, y, z), zt, xt)
    r = robot.move_joints({j: qt[j] for j in ARM_JOINTS[s]}, 0.4, intent="Raise the right thumb 1 cm, sliding up just in front of the cover's bottom layer and behind the duvet's foot edge.", expect="the cover's bottom layer does not rise; the duvet's foot edge may lift or shift by up to 1.5 cm")
    b3 = np.array(r["perceived_objects"]["bedding_landmarks"]["cover_opening_bottom_3"]); lag = r["right_finger_lag_rad"]
    ex = r["perceived_objects"]["bedding_extent"]["duvet"]
    print(f"z {z:.3f} y {y:.3f} thumb {np.round(ptip(r['joint_pos'],s,'thumb'),3)} index {np.round(ptip(r['joint_pos'],s,'index'),3)} b3 d {np.round(b3-b3ref,3)} lag th {lag['thumb']:.3f} duvet maxz {ex['bbox_max'][2]:.3f} wd {r.get('watchdog',{}).get('stopped')}")
    if b3[2]-b3ref[2] > 0.012:
        y -= 0.005
        print("  bottom lip rising -> back off y to", y)
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
print("QARM", {j: round(qt[j],4) for j in ARM_JOINTS[s]})

