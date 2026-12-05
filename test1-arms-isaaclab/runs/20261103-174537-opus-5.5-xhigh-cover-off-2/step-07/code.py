from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import itertools
obs = robot.observe()
q0 = dict(obs["joint_pos"])
def clipm(n,v):
    lo,hi = kin.limits[n]; lo2,hi2 = lo+0.15, hi-0.15
    if lo2>hi2: return (lo+hi)/2
    return float(np.clip(v,lo2,hi2))
def hand_posture(side, thumb):
    H = HAND_JOINTS[side]; t={}
    t.update(dict(zip(H["index"],[0.95,0.19,0.55,0.15])))
    t.update(dict(zip(H["middle"],[0.45,0.19,1.38,1.24])))
    t.update(dict(zip(H["ring"],[0.1,0.19,1.55,1.2])))
    t.update(dict(zip(H["pinky"],[0.13,0.1,0.19,1.55,1.2])))
    t.update(dict(zip(H["thumb"],thumb)))
    return {k:clipm(k,v) for k,v in t.items()}
OPEN=[1.77,-0.19,-0.37,0.19,0.16]
# search closed thumb within margins: thumb pad 1.4-1.8cm above index pad
res={}
for side in ["right","left"]:
    qq=dict(q0); qq.update(hand_posture(side,OPEN))
    ip = kin.position(qq,f"{side}_index_DP",PAD_POINT["index"])
    tp = kin.position(qq,f"{side}_thumb_DP",PAD_POINT["thumb"])
    print(side,"open: thumb-index", np.round(tp-ip,3))
    tj=HAND_JOINTS[side]["thumb"]
    grids=[np.linspace(kin.limits[j][0]+0.15,kin.limits[j][1]-0.15,7) for j in tj]
    best=None
    for vals in itertools.product(*grids):
        q2=dict(qq); 
        for j,v in zip(tj,vals): q2[j]=v
        d=kin.position(q2,f"{side}_thumb_DP",PAD_POINT["thumb"])-ip
        s=abs(d[2]-0.012)+np.linalg.norm(d[:2])
        if best is None or s<best[0]: best=(s,vals,d)
    print(side,"closed thumb",np.round(best[1],3),"d",np.round(best[2],3))
    res[side]=[round(float(v),3) for v in best[1]]
print("CLOSED",res)

