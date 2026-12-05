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
def lk(qq, ln, off=(0,0,0)):
    Tl = kin.fk(qq, ln); return R.T @ (Tl[:3,:3]@np.array(off)+Tl[:3,3]-p)
qq = dict(q0)
TH=[]
for cfe in np.arange(0.0,1.85,0.1):
  for caa in [-0.3,-0.15,0,0.15,0.3]:
    for mfe in np.arange(-0.5,1.35,0.1):
      for maa in [-0.3,0,0.3]:
        for ip in [0,0.3,0.6,0.9,1.2]:
          qq["right_thumb_CMC_FE"]=cfe; qq["right_thumb_CMC_AA"]=caa; qq["right_thumb_MCP_FE"]=mfe; qq["right_thumb_MCP_AA"]=maa; qq["right_thumb_IP"]=ip
          pt,n = padh(qq,"thumb")
          if 0.045<=pt[0]<=0.075 and -0.01<=pt[1]<=0.035 and 0.06<=pt[2]<=0.095:
              TH.append(((cfe,caa,mfe,maa,ip),pt,n))
print("n", len(TH), round(time.time()-t0,1))
TH.sort(key=lambda r:-r[2][2])
for r in TH[:30]:
    qq=dict(q0)
    for j,v in zip(HAND_JOINTS["right"]["thumb"], r[0]): qq[j]=v
    print(np.round(r[0],2), "pad", np.round(r[1],3), "n", np.round(r[2],2), "PP", np.round(lk(qq,"right_thumb_PP"),3), "DP", np.round(lk(qq,"right_thumb_DP"),3))

