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
t = {}
for s in ["left","right"]:
    R0 = Rh(q0, s); qq, e = ik_tip(q0, s, tip(q0, s) + np.array([0,-0.04,0.01]), R0[:,2], R0[:,0])
    t.update({j: qq[j] for j in ARM_JOINTS[s]})
lm0 = obs["perceived_objects"]["bedding_landmarks"]; ex0 = obs["perceived_objects"]["bedding_extent"]
r = robot.move_joints(t, 1.5, intent="Test pull: move both pinching hands 4 cm back toward the robot and 1 cm up to see which cloth comes with them.", expect="whatever is pinched follows the hands by up to 4 cm; the rest of the bedding stays")
print("wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm1 = r["perceived_objects"]["bedding_landmarks"]; ex1 = r["perceived_objects"]["bedding_extent"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.006: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
for nm in ["duvet_cover","duvet"]:
    print(nm, "before", ex0[nm], "\n    after", ex1[nm])
jp = r["joint_pos"]
for s in ["left","right"]:
    print(s, "tips", np.round(kin.position(jp, f"{s}_thumb_DP", TIP),3), np.round(kin.position(jp, f"{s}_index_DP", TIP),3))
q = jev.ask(r, {"Lh": ("choice", "What is the LEFT hand pinching between thumb and index?", {"nothing":"nothing","bottom":"the cover's bottom layer edge","top":"the cover's top layer edge","duvet":"the duvet's edge","duvet_bottom":"the duvet together with the cover's bottom layer"}),
                "Rh": ("choice", "What is the RIGHT hand pinching between thumb and index?", {"nothing":"nothing","bottom":"the cover's bottom layer edge","top":"the cover's top layer edge","duvet":"the duvet's edge","duvet_bottom":"the duvet together with the cover's bottom layer"})})
print(q)

