from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import itertools
obs = robot.observe()
q0 = dict(obs["joint_pos"])
T = kin.fk(q0, "right_hand_C_MC"); R = T[:3,:3]; p = T[:3,3]
def padh(qq, f):
    Tl = kin.fk(qq, f"right_{f}_DP")
    pt = Tl[:3,:3] @ np.array(PAD_POINT[f]) + Tl[:3,3]
    Rn = R.T @ Tl[:3,:3]
    return R.T @ (pt - p), Rn
# pad normal in DP frame: derive from pad_normal at current config
for f in FINGERS:
    Tl = kin.fk(q0, f"right_{f}_DP")
    n_dp = Tl[:3,:3].T @ np.array(pad_normal(obs, f))
    print(f, "pad normal in DP frame", np.round(n_dp,3))
nd = {f: (kin.fk(q0, f"right_{f}_DP")[:3,:3].T @ np.array(pad_normal(obs, f))) for f in FINGERS}
# index finger sweep
print("--- index: MCP, PIP, DIP -> pad(h), normal(h)")
qq = dict(q0)
res=[]
for m in np.arange(0,1.45,0.1):
  for pi in np.arange(0,1.6,0.1):
    for d in [0.3*pi, 0.6*pi]:
      qq["right_index_MCP_FE"]=m; qq["right_index_PIP"]=pi; qq["right_index_DIP"]=d
      pt,Rn = padh(qq,"index"); n = Rn@nd["index"]
      res.append((m,pi,d,pt,n))
# configs with pad at x_h in 0.045..0.065 and normal z component < -0.7
good=[r for r in res if 0.045<=r[3][0]<=0.066 and r[4][2]<-0.75]
for r in good[::max(1,len(good)//25)]:
    print(np.round(r[:3],2), np.round(r[3],3), np.round(r[4],2))
# check sign of MCP_AA for index
for aa in [-0.3,0.3]:
    qq=dict(q0); qq["right_index_MCP_AA"]=aa
    print("index AA",aa, np.round(padh(qq,"index")[0],3))
    qq=dict(q0); qq["right_pinky_MCP_AA"]=aa
    print("pinky AA",aa, np.round(padh(qq,"pinky")[0],3))

