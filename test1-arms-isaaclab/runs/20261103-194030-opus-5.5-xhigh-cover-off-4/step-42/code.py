from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
start_arm = {"left": [-0.082,-0.147,0.321,0.054,-1.254,0.28,0.895], "right": [-0.045,-0.136,0.071,0.084,1.53,-0.042,-0.902]}
start_hand = {"left": {"thumb":[1.727,0.115,-0.404,0.06,0.123],"index":[1.116,0.259,0.619,0.178],"middle":[1.414,0.302,1.001,1.2],"ring":[1.411,0.294,1.0,1.2],"pinky":[0.112,1.412,0.293,1.001,1.2]},
              "right":{"thumb":[1.748,0.108,-0.406,0.057,0.123],"index":[1.108,0.252,0.622,0.18],"middle":[1.41,0.302,1.0,1.2],"ring":[1.411,0.295,1.0,1.2],"pinky":[0.104,1.412,0.297,1.0,1.2]}}
TIP = (0.02, 0.0, 0.0)
qs = dict(q0); qs["waist_pitch_joint"] = 0.486; qs["waist_yaw_joint"]=0.001; qs["waist_roll_joint"]=0.001
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], start_arm[s]): qs[j]=v
    for f,vals in start_hand[s].items():
        for j,v in zip(HAND_JOINTS[s][f], vals): qs[j]=v
open_hand = {}
for s in ["left","right"]:
    for f,vals in start_hand[s].items():
        for j,v in zip(HAND_JOINTS[s][f], vals): open_hand[j]=v
    for j,v in zip(HAND_JOINTS[s]["index"], [0.55,0.25,0.3,0.15]): open_hand[j]=v
close_hand = {}
for s in ["left","right"]:
    for j,v in zip(HAND_JOINTS[s]["index"], start_hand[s]["index"]): close_hand[j]=v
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
plans = {}
for s in ["left","right"]:
    Tf = tip(qs, s); R0 = Rh(qs, s); z_t = R0[:,2]; x_t = R0[:,0]
    qo = dict(qs); qo.update(open_hand)
    seq = []
    qq = qo
    for lab, d in [("M1",(0,-0.13,-0.045)),("M2",(0,-0.005,-0.045)),("M3",(0,-0.003,0.0))]:
        qq, e = ik_tip(qq, s, Tf+np.array(d), z_t, x_t)
        it = np.array(kin.position(qq, f"{s}_index_DP", TIP))
        seq.append({j: qq[j] for j in ARM_JOINTS[s]})
        print(s, lab, "err", round(e,4), "thumb tip", np.round(tip(qq,s),3), "index tip", np.round(it,3))
    plans[s] = seq
def tg(i):
    t = {}
    for s in ["left","right"]: t.update(plans[s][i])
    return t
lm0 = obs["perceived_objects"]["bedding_landmarks"]; ex0 = obs["perceived_objects"]["bedding_extent"]
t1 = tg(0); t1.update(open_hand); t1["waist_pitch_joint"]=0.486
r = robot.move_joints(t1, 2.0, intent="Bring both hands in an open pinch shape to just in front of the cover's foot opening, below the top layer's edge.", expect="no cloth moves; hands do not touch the bedding")
print("M1 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(tg(1), 1.5, intent="Slide both open pinches 12 cm into the cover's open foot end, under the top layer's edge and below the duvet's foot edge, thumbs ending against the cover's bottom layer.", expect="cloth moves less than 2 cm; the thumbs touch the cover's bottom layer lightly")
print("M2 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(tg(2), 1.0, intent="Raise both hands 4.5 cm so each thumb slides up the bottom layer and behind the duvet's hanging foot edge, index fingers in front of it.", expect="the duvet's foot edge may lift slightly; cloth moves less than 2 cm")
print("M3 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(close_hand, 1.0, intent="Close the index fingers toward the thumbs to pinch the duvet's foot edge.", expect="the pinches close on the duvet's foot edge; the fingers stop short (lag); nothing moves more than 1 cm")
print("M4 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
jp = r["joint_pos"]
for s in ["left","right"]:
    print(s, "index", [round(jp[j],3) for j in HAND_JOINTS[s]["index"]], "thumb", [round(jp[j],3) for j in HAND_JOINTS[s]["thumb"]],
          "tips", np.round(kin.position(jp, f"{s}_thumb_DP", TIP),3), np.round(kin.position(jp, f"{s}_index_DP", TIP),3))
print("ARMS_M3", {j: round(v,4) for j,v in tg(2).items()})

