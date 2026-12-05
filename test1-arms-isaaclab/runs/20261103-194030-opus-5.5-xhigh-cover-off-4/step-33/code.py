from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
side="right"; H = HAND_JOINTS[side]
def mid_pads(q):
    t = np.array(kin.position(q, "right_thumb_DP", PAD_POINT["thumb"])); i = np.array(kin.position(q, "right_index_DP", PAD_POINT["index"]))
    return (t+i)/2, t, i
def Rh(q): return kin.fk(q, "right_hand_C_MC")[:3,:3]
def ik_mid(q_init, p_t, z_t, x_t, joints, wrot=0.3, iters=400, damp=0.05, margin=0.15):
    q = dict(q_init)
    z_t = np.array(z_t,float)/np.linalg.norm(z_t); x_t = np.array(x_t,float) - np.dot(x_t, z_t)*z_t; x_t/=np.linalg.norm(x_t)
    for it in range(iters):
        p = mid_pads(q)[0]; R = Rh(q)
        e_p = np.array(p_t) - p; e_r = 0.5*(np.cross(R[:,2], z_t) + np.cross(R[:,0], x_t))
        if np.linalg.norm(e_p) < 0.002 and np.linalg.norm(e_r) < 0.02: break
        e = np.concatenate([e_p, wrot*e_r]); J = np.zeros((6, len(joints)))
        for k,j in enumerate(joints):
            qq = dict(q); qq[j] += 1e-4; p2 = mid_pads(qq)[0]; R2 = Rh(qq); J[:3,k] = (p2-p)/1e-4
            dR = R2 @ R.T; J[3:,k] = wrot*np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/2/1e-4
        dqv = J.T @ np.linalg.solve(J@J.T + damp**2*np.eye(6), e)
        for k,j in enumerate(joints):
            lo, hi = kin.limits[j]; q[j] = float(np.clip(q[j] + dqv[k], lo+margin, hi-margin))
    return q, np.linalg.norm(np.array(p_t)-mid_pads(q)[0])
pinch_open = {H["thumb"][0]: 1.75, H["thumb"][1]: 0.1, H["thumb"][2]: -0.4, H["thumb"][3]: 0.06, H["thumb"][4]: 0.12,
              H["index"][0]: 0.55, H["index"][1]: 0.25, H["index"][2]: 0.3, H["index"][3]: 0.15}
for f in ["middle","ring"]:
    pinch_open.update({H[f][0]: 1.4, H[f][1]: 0.3, H[f][2]: 1.0, H[f][3]: 1.2})
pinch_open.update({H["pinky"][0]: 0.1, H["pinky"][1]: 1.4, H["pinky"][2]: 0.3, H["pinky"][3]: 1.0, H["pinky"][4]: 1.2})
lm0 = obs["perceived_objects"]["bedding_landmarks"]
dc = np.array(lm0["duvet_corner_foot_xpos"]); cc = np.array(lm0["cover_corner_foot_xpos"])
print("duvet corner", dc, "cover corner", cc)
mid = np.array([dc[0]+0.008, dc[1]-0.002, max(dc[2]+0.032, 0.43)])
qa = dict(q0); qa.update(pinch_open)
qF, eF = ik_mid(qa, mid, (0,0,-1), (0,1,0), ARM_JOINTS[side])
qA, eA = ik_mid(qF, mid + np.array([0.04,-0.05,0.01]), (0,0,-1), (0,1,0), ARM_JOINTS[side])
qH, eH = ik_mid(qA, mid + np.array([0.04,-0.05,0.10]), (0,0,-1), (0,1,0), ARM_JOINTS[side])
for lab, qq, e in [("H",qH,eH),("A",qA,eA),("F",qF,eF)]:
    m,t,i = mid_pads(qq); print(lab, "err", round(e,3), "thumb", np.round(t,3), "index", np.round(i,3), "pinky", np.round(kin.position(qq,'right_pinky_DP',PAD_POINT['pinky']),3))
def arm(qq): return {j: qq[j] for j in ARM_JOINTS[side]}
tH = arm(qH); tH.update(pinch_open)
r = robot.move_joints(tH, 2.0, intent="Lower the right hand in an open thumb-index pinch shape to a point above and in front-right of the duvet's +x foot corner.", expect="no cloth moves; the hand stays clear of the bedding")
print("H wd", r.get("watchdog"))
r = robot.move_joints(arm(qA), 1.2, intent="Lower the open pinch to the height of the duvet's corner tip, still 5 cm in front of it.", expect="no cloth moves")
print("A wd", r.get("watchdog"))
r = robot.move_joints(arm(qF), 1.2, intent="Move the open pinch diagonally in so the thumb goes just behind the duvet's hanging corner and the index just in front of it.", expect="the duvet's corner may be touched lightly (moves under 2 cm); the cover's corner does not move")
print("F wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
print("pads", {k: np.round(v,3) for k,v in finger_pads(r).items()})
print("ARM_F", {j: round(qF[j],4) for j in ARM_JOINTS[side]})

