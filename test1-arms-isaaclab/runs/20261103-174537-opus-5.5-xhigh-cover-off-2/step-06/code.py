from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
def lims(n): 
    lo,hi = kin.limits[n]; return lo+0.15, hi-0.15
for side in ["right","left"]:
    T = kin.fk(q, f"{side}_hand_C_MC"); R=T[:3,:3]
    ip0 = kin.position(q, f"{side}_index_DP", PAD_POINT["index"])
    tj = HAND_JOINTS[side]["thumb"]
    best=[]
    grids = [np.linspace(*lims(j),6) for j in tj]
    for vals in itertools.product(*grids) if False else []:
        pass
    import itertools
    for vals in itertools.product(*grids):
        qq=dict(q)
        for j,v in zip(tj,vals): qq[j]=v
        tp = kin.position(qq, f"{side}_thumb_DP", PAD_POINT["thumb"])
        d = tp-ip0
        # want thumb above index by 4-6cm, small lateral offset
        horiz = np.linalg.norm(d[:2])
        score = abs(d[2]-0.05)+horiz
        best.append((score, vals, np.round(d,3)))
    best.sort(key=lambda t:t[0])
    print(side, "current thumb", [round(q[j],3) for j in tj])
    for b in best[:6]:
        print(side, round(b[0],3), np.round(b[1],3), b[2])

