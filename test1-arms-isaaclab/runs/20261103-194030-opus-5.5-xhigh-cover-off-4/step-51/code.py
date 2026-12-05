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
print("hand joints now", {f: [round(q0[j],2) for j in H[f]] for f in ["thumb","index","pinky"]})
print("lag now", obs["right_finger_lag_rad"])
# desired orientation: start-pose like (fingers down, palm +y)
zt = np.array([0.124, 0.15, -0.981]); xt = np.array([-0.137, 0.982, 0.133])
x = 0.455
q, e = ik_f(q0, s, "thumb", (x, -1.10, 0.548), zt, xt)
r = robot.move_joints({j: q[j] for j in ARM_JOINTS[s]}, 1.0, intent="Hold the right open pinch 6 cm in front of the cover's bottom layer at thumb height 0.548 m.", expect="no cloth moves more than 1 cm")
print("start: target", (x,-1.10,0.548), "actual thumb", np.round(ptip(r['joint_pos'],s,'thumb'),3), "lag", r["right_finger_lag_rad"])
base_lag = r["right_finger_lag_rad"]["thumb"]
lmref = np.array(r["perceived_objects"]["bedding_landmarks"]["cover_opening_bottom_3"])
y = -1.10; qc = dict(r["joint_pos"]); qt = dict(q); contact_y=None
while y < -1.010:
    y += 0.008
    qt, e = ik_f(qt, s, "thumb", (x, y, 0.548), zt, xt)
    r = robot.move_joints({j: qt[j] for j in ARM_JOINTS[s]}, 0.4, intent="Inch the right thumb 8 mm toward the bed, feeling for the cover's bottom layer.", expect="the thumb may lightly touch the cover's bottom layer; cloth moves less than 1 cm")
    lag = r["right_finger_lag_rad"]; b3 = np.array(r["perceived_objects"]["bedding_landmarks"]["cover_opening_bottom_3"])
    act = ptip(r['joint_pos'],s,'thumb')
    print(f"y {y:.3f} actual thumb {np.round(act,3)} lag th {lag['thumb']:.3f} ix {lag['index']:.3f} b3 d {np.round(b3-lmref,3)} wd {r.get('watchdog',{}).get('stopped')}")
    if lag['thumb'] > base_lag + 0.05 or np.linalg.norm(b3-lmref) > 0.012 or r.get('watchdog',{}).get('stopped'):
        contact_y = y; break
print("contact_y", contact_y)
print("QARM", {j: round(qt[j],4) for j in ARM_JOINTS[s]})

