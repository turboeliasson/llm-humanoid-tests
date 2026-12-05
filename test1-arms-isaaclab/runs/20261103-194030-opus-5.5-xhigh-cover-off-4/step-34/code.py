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
lm0 = obs["perceived_objects"]["bedding_landmarks"]
dc = np.array(lm0["duvet_corner_foot_xpos"]); cc = np.array(lm0["cover_corner_foot_xpos"])
m0, t0, i0 = mid_pads(q0)
print("duvet corner", dc, "cover corner", cc, "mid now", np.round(m0,3))
target = np.array([dc[0]+0.012, m0[1], m0[2]])
qF, eF = ik_mid(q0, target, (0,0,-1), (0,1,0), ARM_JOINTS[side])
m,t,i = mid_pads(qF); print("F2 err", round(eF,3), "thumb", np.round(t,3), "index", np.round(i,3))
r = robot.move_joints({j: qF[j] for j in ARM_JOINTS[side]}, 1.0, intent="Shift the open pinch 2 cm toward the bed's centre so the duvet's hanging corner sits between the thumb (behind) and index (in front).",
                      expect="the duvet's corner may be nudged by up to 2 cm; the cover's corner stays")
print("wd", r.get("watchdog"))
lmA = r["perceived_objects"]["bedding_landmarks"]
print("after shift duvet corner", np.round(lmA["duvet_corner_foot_xpos"],3), "cover corner", np.round(lmA["cover_corner_foot_xpos"],3))
close = {H["index"][0]: 1.2, H["index"][2]: 0.7, H["index"][3]: 0.2, H["thumb"][0]: 1.85}
r = robot.move_joints(close, 1.0, intent="Close the thumb-index pinch on the duvet's hanging +x foot corner.",
                      expect="the pinch closes on the duvet's corner; the duvet corner moves less than 2 cm; the cover's corner does not move")
print("close wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
jp = r["joint_pos"]
print({f: [round(jp[j],2) for j in H[f]] for f in ["thumb","index"]})
print("pads", {k: np.round(v,3) for k,v in finger_pads(r).items() if k in ["thumb","index"]})

