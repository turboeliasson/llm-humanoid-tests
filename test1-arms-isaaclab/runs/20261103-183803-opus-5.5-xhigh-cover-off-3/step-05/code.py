from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
print([a for a in dir(kin) if not a.startswith('_')])
print("hp check", np.round(kin.position(q,"right_hand_C_MC",PALM_POINT['right']),3), np.round(hand_point(obs,'right'),3))
for ln in ["left_knee_link","right_knee_link","left_hip_pitch_link","left_ankle_roll_link","right_ankle_roll_link","left_knee_joint"]:
    try:
        print(ln, np.round(kin.fk(q, ln)[:3,3],3))
    except Exception as e:
        print(ln, "err", e)

MARG=0.15
def clipq(name, v):
    lo,hi = kin.limits[name]; return float(np.clip(v, lo+MARG, hi-MARG))
def rotvec(R):
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-6: return np.zeros(3)
    w = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(th))
    return w*th
def pose_ik(q0, side, target, Rt=None, wrot=0.3, iters=60):
    link = f"{side}_hand_C_MC"; off = PALM_POINT[side]; js = ARM_JOINTS[side]
    qq = dict(q0)
    for it in range(iters):
        T = kin.fk(qq, link); p = kin.position(qq, link, off)
        e = np.array(target) - p
        if Rt is not None:
            er = rotvec(Rt @ T[:3,:3].T)*wrot; e = np.concatenate([e, er])
        if np.linalg.norm(e) < 1e-3: break
        J = np.zeros((len(e), len(js))); h=1e-4
        for k,j in enumerate(js):
            q2 = dict(qq); q2[j] += h
            T2 = kin.fk(q2, link); p2 = kin.position(q2, link, off)
            d = (p2-p)/h
            if Rt is not None:
                dr = rotvec(T2[:3,:3] @ T[:3,:3].T)/h*wrot; d = np.concatenate([d, dr])
            J[:,k] = d
        lam = 0.05
        dq = J.T @ np.linalg.solve(J@J.T + lam**2*np.eye(len(e)), e)
        for k,j in enumerate(js):
            qq[j] = clipq(j, qq[j] + float(np.clip(dq[k], -0.2, 0.2)))
    T = kin.fk(qq, link); p = kin.position(qq, link, off)
    perr = np.linalg.norm(np.array(target)-p)
    rerr = np.linalg.norm(rotvec(Rt @ T[:3,:3].T)) if Rt is not None else 0
    return qq, perr, rerr
R0 = {s: kin.fk(q, f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
tests = {"right": [(0.45,-1.16,0.56),(0.45,-1.10,0.56),(0.45,-1.20,0.85),(0.45,-0.85,0.90),(0.45,-0.75,0.85)],
         "left":  [(0.0,-1.16,0.57),(0.0,-1.10,0.57),(0.0,-1.20,0.85),(0.0,-0.85,0.90),(0.0,-0.75,0.85)]}
for side, tl in tests.items():
    for t in tl:
        qs, pe, re = pose_ik(q, side, t, R0[side])
        wr = kin.position(qs, f"{side}_wrist_yaw_link", (0,0,0)); el = kin.position(qs, f"{side}_elbow_link",(0,0,0))
        print(side, t, "perr %.3f rerr %.3f"%(pe,re), "wrist", np.round(wr,3), "elbow", np.round(el,3), [round(qs[j],2) for j in ARM_JOINTS[side]])

