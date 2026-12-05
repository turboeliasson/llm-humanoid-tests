from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import itertools, time
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"])
T = kin.fk(q0, "right_hand_C_MC"); R = T[:3,:3]; p = T[:3,3]
def padh(qq, f):
    Tl = kin.fk(qq, f"right_{f}_DP")
    pt = Tl[:3,:3] @ np.array(PAD_POINT[f]) + Tl[:3,3]
    Rn = R.T @ Tl[:3,:3]
    return R.T @ (pt - p), Rn[:,1]
def linkh(qq, ln):
    Tl = kin.fk(qq, ln); return R.T @ (Tl[:3,3]-p)
# Thumb search
qq = dict(q0)
th=[]
for cfe in np.arange(0.0,1.92,0.19):
  for caa in [-0.3,-0.15,0,0.15,0.3]:
    for mfe in np.arange(-0.4,1.35,0.17):
      for maa in [-0.3,0,0.3]:
        for ip in np.arange(0,1.65,0.2):
          qq["right_thumb_CMC_FE"]=cfe; qq["right_thumb_CMC_AA"]=caa; qq["right_thumb_MCP_FE"]=mfe; qq["right_thumb_MCP_AA"]=maa; qq["right_thumb_IP"]=ip
          pt,n = padh(qq,"thumb")
          if 0.04<=pt[0]<=0.068 and -0.015<=pt[1]<=0.035 and n[2]>0.5:
              th.append(((cfe,caa,mfe,maa,ip), pt, n))
print("thumb candidates", len(th), "time", round(time.time()-t0,1))
th.sort(key=lambda r: r[1][2])
for r in th[::max(1,len(th)//30)]:
    print(np.round(r[0],2), np.round(r[1],3), np.round(r[2],2))
print("thumb z_h range", round(th[0][1][2],3), round(th[-1][1][2],3))

