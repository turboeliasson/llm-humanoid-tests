from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def padpt(q, side, f="middle"):
    return np.array(kin.position(q, f"{side}_{f}_DP", PAD_POINT[f] if side=="right" else (PAD_POINT[f][0], -PAD_POINT[f][1], 0)))
def Rh(q, side): return kin.fk(q, f"{side}_hand_C_MC")[:3,:3]
def ik_pad(q_init, side, p_t, z_t, x_t, wrot=0.3, iters=400, damp=0.05, margin=0.15):
    joints = ARM_JOINTS[side]; q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p = padpt(q, side); R = Rh(q, side)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.002 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2 = padpt(qq, side); R2 = Rh(qq, side); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    return q, np.linalg.norm(np.array(p_t)-padpt(q, side))
hand = {}
for s in ["left","right"]:
    H = HAND_JOINTS[s]
    for f in ["index","middle","ring"]:
        hand.update({H[f][0]: 0.35, H[f][1]: 0.0, H[f][2]: 0.25, H[f][3]: 0.15})
    hand.update({H["pinky"][0]: 0.05, H["pinky"][1]: 0.35, H["pinky"][2]: 0.0, H["pinky"][3]: 0.25, H["pinky"][4]: 0.15})
    hand.update({H["thumb"][0]: 0.0, H["thumb"][1]: 0.0, H["thumb"][2]: -0.3, H["thumb"][3]: 0.0, H["thumb"][4]: 0.1})
qh = dict(q0); qh.update(hand)
plan = {}
for s, x in [("left", 0.07), ("right", 0.39)]:
    seq = []
    qq = qh
    for lab, p in [("P0",(x,-1.150,0.590)),("P1",(x,-1.078,0.590)),("P2",(x,-1.078,0.505)),("P3",(x,-1.150,0.505))]:
        qq, e = ik_pad(qq, s, p, (0,0.25,-1), (0,1,0.25))
        seq.append((lab, {j: qq[j] for j in ARM_JOINTS[s]}, e))
        print(s, lab, "err", round(e,3), "knuckle z", round(float((kin.fk(qq, f"{s}_hand_C_MC")[:3,:3]@np.array([0,0,0.096]) + kin.fk(qq, f"{s}_hand_C_MC")[:3,3])[2]),3),
              "index pad", np.round(padpt(qq, s, "index"),3), "pinky pad", np.round(padpt(qq, s, "pinky"),3))
    plan[s] = seq
def tgt(i):
    t = {}
    for s in ["left","right"]: t.update(plan[s][i][1])
    return t
ex0 = obs["perceived_objects"]["bedding_extent"]; lm0 = obs["perceived_objects"]["bedding_landmarks"]
t0 = tgt(0); t0.update(hand)
r = robot.move_joints(t0, 2.0, intent="Bring both hands, fingers pointing down and slightly curled, to 4 cm in front of the duvet strip that hangs below the cover's top edge at the foot end.", expect="no cloth moves; hands do not touch the bedding")
print("P0 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(tgt(1), 1.0, intent="Press the fingertips about 2 cm into the hanging duvet strip below the cover's top edge.", expect="the fingertips press into the duvet; the cover's top edge and bottom edge move less than 2 cm")
print("P1 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(tgt(2), 1.5, intent="Drag the pressed fingertips 8 cm straight down so friction slides the duvet down over the foot edge, out of the cover.", expect="the duvet slides down a few cm over the foot edge (duvet points move toward the foot); the cover's edges move less than 2 cm")
print("P2 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
ex2 = r["perceived_objects"]["bedding_extent"]; lm2 = r["perceived_objects"]["bedding_landmarks"]
r = robot.move_joints(tgt(3), 1.0, intent="Pull the fingertips 7 cm back off the duvet.", expect="the duvet stays where it was dragged; nothing else moves")
print("P3 wd", r.get("watchdog"))
ex3 = r["perceived_objects"]["bedding_extent"]; lm3 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm3[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm3[k],3), "d", np.round(d,3))
for nm in ["duvet_cover","duvet"]:
    print(nm, "before", ex0[nm], "\n   after drag", ex2[nm], "\n   after release", ex3[nm])

