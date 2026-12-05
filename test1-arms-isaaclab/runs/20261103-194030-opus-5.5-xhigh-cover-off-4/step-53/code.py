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
lm0 = obs["perceived_objects"]["bedding_landmarks"]; ex0 = obs["perceived_objects"]["bedding_extent"]
r = robot.move_joints(dict(zip(H["index"], [1.12, 0.25, 0.65, 0.2])), 1.0, intent="Close the right index finger up toward the thumb to pinch whatever duvet edge is between them.", expect="the pinch closes on the duvet's foot edge; the index stops short; nothing moves more than 1.5 cm")
print("close wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
jp = r["joint_pos"]
print("index joints", [round(jp[j],3) for j in H["index"]], "thumb", np.round(ptip(jp,s,'thumb'),3), "index tip", np.round(ptip(jp,s,'index'),3))
print("pads", {k: np.round(v,3) for k,v in finger_pads(r).items() if k in ["thumb","index"]})
ex1 = r["perceived_objects"]["bedding_extent"]
# test lift + pull
zt = np.array([0.124, 0.15, -0.981]); xt = np.array([-0.137, 0.982, 0.133])
qt, e = ik_f(dict(jp), s, "thumb", ptip(jp,s,'thumb') + np.array([0,-0.03,0.03]), zt, xt)
r = robot.move_joints({j: qt[j] for j in ARM_JOINTS[s]}, 1.2, intent="Test: lift the right pinch 3 cm and pull it 3 cm back to see if the duvet's foot edge comes with it while the cover stays.", expect="the duvet's foot edge follows the hand by up to 4 cm; the cover's top and bottom edges move less than 1.5 cm")
print("test wd", r.get("watchdog"), "lag", r["right_finger_lag_rad"])
lm2 = r["perceived_objects"]["bedding_landmarks"]; ex2 = r["perceived_objects"]["bedding_extent"]
for k in lm0:
    d = np.array(lm2[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm2[k],3), "d", np.round(d,3))
for nm in ["duvet_cover","duvet"]:
    print(nm, "0", ex0[nm]["bbox_min"], ex0[nm]["bbox_max"], "\n  closed", ex1[nm]["bbox_min"], ex1[nm]["bbox_max"], "\n  pulled", ex2[nm]["bbox_min"], ex2[nm]["bbox_max"])
print("thumb now", np.round(ptip(r['joint_pos'],s,'thumb'),3), "index", np.round(ptip(r['joint_pos'],s,'index'),3))
print(jev.ask(r, {"Rh": ("choice", "What is the RIGHT hand pinching between thumb and index?", {"nothing":"nothing","bottom":"the cover's bottom layer","top":"the cover's top layer","duvet":"the duvet only","duvet_cover":"the duvet together with cover cloth"})}))

