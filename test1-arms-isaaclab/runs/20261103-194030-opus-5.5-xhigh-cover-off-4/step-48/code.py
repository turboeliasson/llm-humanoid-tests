from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
TIP=(0.02,0,0)
def ptip(q, s, f): return np.array(kin.position(q, f"{s}_{f}_DP", TIP))
def Rh(q, s): return kin.fk(q, f"{s}_hand_C_MC")[:3,:3]
def ik_f(q_init, s, f, p_t, z_t, x_t, wrot=0.3, iters=400, damp=0.05, margin=0.15):
    joints = ARM_JOINTS[s]; q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p = ptip(q, s, f); R = Rh(q, s)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.0015 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2 = ptip(qq, s, f); R2 = Rh(qq, s); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    return q, np.linalg.norm(np.array(p_t)-ptip(q, s, f))
hand = {}; close = {}
for s in ["left","right"]:
    H = HAND_JOINTS[s]
    hand.update(dict(zip(H["thumb"], [1.75, 0.1, -0.4, 0.06, 0.12])))
    hand.update(dict(zip(H["index"], [0.55, 0.25, 0.3, 0.15])))
    for f in ["middle","ring"]: hand.update(dict(zip(H[f], [0.1, 0.0, 0.1, 0.1])))
    hand.update(dict(zip(H["pinky"], [0.05, 0.1, 0.0, 0.1, 0.1])))
    close.update(dict(zip(H["index"], [1.15, 0.25, 0.65, 0.2])))
qh = dict(q0); qh.update(hand)
tilt=0.3; f_dir = (0, np.cos(tilt), -np.sin(tilt)); n_dir = (0, -np.sin(tilt), -np.cos(tilt))
seqs = {s: [] for s in ["left","right"]}
for s, x in [("left", 0.03), ("right", 0.43)]:
    qq = qh
    for p in [(x,-1.15,0.70),(x,-1.15,0.615),(x,-1.08,0.615),(x,-1.08,0.685)]:
        qq, e = ik_f(qq, s, "index", p, f_dir, n_dir)
        seqs[s].append({j: qq[j] for j in ARM_JOINTS[s]}); print(s, p, "err", round(e,4))
def tg(i):
    t = {}
    for s in seqs: t.update(seqs[s][i])
    return t
lm0 = obs["perceived_objects"]["bedding_landmarks"]
t = tg(0); t.update(hand)
r = robot.move_joints(t, 2.0, intent="Turn both hands palm-down with fingers pointing into the bed, 3 cm in front of the cover's top-layer edge, above it.", expect="no cloth moves more than 1.5 cm; hands do not touch the bedding")
print("Q0 wd", r.get("watchdog"))
r = robot.move_joints(tg(1), 1.0, intent="Lower both palm-down hands so the index fingertips sit just below the cover's top-layer edge, in front of it.", expect="cloth moves less than 1.5 cm")
print("Q1 wd", r.get("watchdog"))
r = robot.move_joints(tg(2), 1.2, intent="Push both hands 7 cm toward the bed so the index fingertips slip under the cover's top-layer edge into the gap in front of the duvet; thumbs stay in front of the top layer.", expect="the cover's top edge may ride up onto the index fingers; cloth moves less than 3 cm")
print("Q2 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(tg(3), 1.0, intent="Raise both hands 7 cm so the index fingers rise behind the cover's top-layer edge.", expect="the cover's top edge lifts a few cm with the hands; the duvet barely moves")
print("Q3 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(close, 1.0, intent="Curl the index fingers back toward the thumbs to pinch the cover's top-layer edge.", expect="the pinch closes on the cover's top layer edge; nothing moves more than 2 cm")
print("close wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
jp = r["joint_pos"]
for s in ["left","right"]:
    print(s, "index", [round(jp[j],2) for j in HAND_JOINTS[s]["index"]], "tips idx", np.round(ptip(jp,s,"index"),3), "thumb", np.round(ptip(jp,s,"thumb"),3))
print("SEQ3", {j: round(v,4) for j,v in tg(3).items()})

