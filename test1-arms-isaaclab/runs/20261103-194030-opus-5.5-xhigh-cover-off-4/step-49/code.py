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
# step 1: open index, move back 8 cm in current orientation
opn = {}
for s in ["left","right"]: opn.update(dict(zip(HAND_JOINTS[s]["index"], [0.55,0.25,0.3,0.15])))
t = dict(opn)
for s in ["left","right"]:
    R0 = Rh(q0, s); qq, e = ik_f(q0, s, "index", ptip(q0,s,"index") + np.array([0,-0.08,0.03]), R0[:,2], R0[:,0])
    t.update({j: qq[j] for j in ARM_JOINTS[s]})
r = robot.move_joints(t, 1.2, intent="Open the index fingers and back both hands 8 cm away from the cover's top edge.", expect="the cover's top edge settles back; nothing moves more than 3 cm")
print("back wd", r.get("watchdog"))
# step 2: go to fingers-down start-like orientation, 12 cm in front of the bed, mid height
start_arm = {"left": [-0.082,-0.147,0.321,0.054,-1.254,0.28,0.895], "right": [-0.045,-0.136,0.071,0.084,1.53,-0.042,-0.902]}
start_hand = {"left": {"thumb":[1.727,0.115,-0.404,0.06,0.123],"index":[1.116,0.259,0.619,0.178],"middle":[1.414,0.302,1.001,1.2],"ring":[1.411,0.294,1.0,1.2],"pinky":[0.112,1.412,0.293,1.001,1.2]},
              "right":{"thumb":[1.748,0.108,-0.406,0.057,0.123],"index":[1.108,0.252,0.622,0.18],"middle":[1.41,0.302,1.0,1.2],"ring":[1.411,0.295,1.0,1.2],"pinky":[0.104,1.412,0.297,1.0,1.2]}}
q1 = dict(r["joint_pos"])
qs = dict(q1); qs["waist_pitch_joint"] = 0.486
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], start_arm[s]): qs[j]=v
    for f,vals in start_hand[s].items():
        for j,v in zip(HAND_JOINTS[s][f], vals): qs[j]=v
hand_open = {}
for s in ["left","right"]:
    for f,vals in start_hand[s].items():
        for j,v in zip(HAND_JOINTS[s][f], vals): hand_open[j]=v
    hand_open.update(dict(zip(HAND_JOINTS[s]["index"], [0.55,0.25,0.3,0.15])))
t2 = dict(hand_open); t2["waist_pitch_joint"] = 0.486
for s in ["left","right"]:
    Tf = ptip(qs, s, "thumb"); R0 = Rh(qs, s)
    qo = dict(qs); qo.update(hand_open)
    qq, e = ik_f(qo, s, "thumb", Tf + np.array([0,-0.15,-0.03]), R0[:,2], R0[:,0])
    print(s, "pre err", round(e,4), "thumb", np.round(ptip(qq,s,"thumb"),3), "index", np.round(ptip(qq,s,"index"),3))
    t2.update({j: qq[j] for j in ARM_JOINTS[s]})
r = robot.move_joints(t2, 2.0, intent="Turn both hands fingers-down, palm toward the bed, in an open pinch 15 cm in front of the foot end, below mattress height.", expect="no cloth moves more than 1.5 cm; hands touch nothing")
print("pre wd", r.get("watchdog"))
lm = r["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_2","cover_opening_bottom_3"]: print(k, np.round(lm[k],3))
print(r["perceived_objects"]["bedding_extent"]["duvet"])
for s in ["left","right"]: print(s, "thumb", np.round(ptip(r["joint_pos"],s,"thumb"),3), "index", np.round(ptip(r["joint_pos"],s,"index"),3), "thumbCMC", round(r["joint_pos"][HAND_JOINTS[s]["thumb"][0]],2))

