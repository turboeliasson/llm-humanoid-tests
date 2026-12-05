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
open_index = {}; thumb_in = {}; close_index = {}
for s in ["left","right"]:
    for j,v in zip(HAND_JOINTS[s]["index"], [0.55,0.25,0.3,0.15]): open_index[j]=v
    for j,v in zip(HAND_JOINTS[s]["thumb"], start_hand[s]["thumb"]): thumb_in[j]=v
    for j,v in zip(HAND_JOINTS[s]["index"], start_hand[s]["index"]): close_index[j]=v
M2 = {}; M3 = {}
for s in ["left","right"]:
    Tf = tip(qs, s); R0 = Rh(qs, s)
    qo = dict(qs); qo.update(open_index)
    qa, ea = ik_tip(qo, s, Tf+np.array([0,-0.005,-0.045]), R0[:,2], R0[:,0])
    qb, eb = ik_tip(qa, s, Tf+np.array([0,-0.003,0.0]), R0[:,2], R0[:,0])
    M2.update({j: qa[j] for j in ARM_JOINTS[s]}); M3.update({j: qb[j] for j in ARM_JOINTS[s]})
    print(s, "M2 err", round(ea,4), "M3 err", round(eb,4))
lm0 = obs["perceived_objects"]["bedding_landmarks"]
t = dict(M2); t.update(open_index); t["waist_pitch_joint"] = 0.486
r = robot.move_joints(t, 1.2, intent="Open the index fingers and lower both hands 4.5 cm inside the cover's foot opening, below the duvet's foot edge.", expect="the cover's top edge may drop back a few cm; cloth points move less than 4 cm")
print("N1 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(thumb_in, 1.2, intent="Swing both thumbs in across the palm, low in the cover's opening below the duvet's edge, so each thumb tip ends just in front of the cover's bottom layer.", expect="thumbs may brush the cover's bottom layer; cloth points move less than 2 cm")
print("N2 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
jp = r["joint_pos"]
for s in ["left","right"]:
    print(s, "thumb", [round(jp[j],2) for j in HAND_JOINTS[s]["thumb"]], "tips", np.round(kin.position(jp, f"{s}_thumb_DP", TIP),3), np.round(kin.position(jp, f"{s}_index_DP", TIP),3))
r = robot.move_joints(M3, 1.0, intent="Raise both hands 4.5 cm so the thumbs slide up behind the duvet's hanging foot edge with the index fingers in front of it.", expect="the duvet's foot edge may lift slightly; cloth points move less than 2 cm")
print("N3 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
r = robot.move_joints(close_index, 1.0, intent="Close the index fingers toward the thumbs to pinch the duvet's foot edge.", expect="the pinches close on the duvet's foot edge and the fingers stop short; nothing moves more than 1 cm")
print("N4 wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
jp = r["joint_pos"]
for s in ["left","right"]:
    print(s, "index", [round(jp[j],3) for j in HAND_JOINTS[s]["index"]], "thumb", [round(jp[j],3) for j in HAND_JOINTS[s]["thumb"]],
          "tips", np.round(kin.position(jp, f"{s}_thumb_DP", TIP),3), np.round(kin.position(jp, f"{s}_index_DP", TIP),3))
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))

