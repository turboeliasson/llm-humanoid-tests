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
qq = dict(q0)
allp=[]
for cfe in np.arange(-0.15,1.92,0.23):
  for caa in [-0.3,0,0.3]:
    for mfe in np.arange(-0.5,1.4,0.24):
      for maa in [-0.3,0,0.3]:
        for ip in np.arange(0,1.75,0.25):
          qq["right_thumb_CMC_FE"]=cfe; qq["right_thumb_CMC_AA"]=caa; qq["right_thumb_MCP_FE"]=mfe; qq["right_thumb_MCP_AA"]=maa; qq["right_thumb_IP"]=ip
          pt,n = padh(qq,"thumb")
          allp.append(((cfe,caa,mfe,maa,ip), pt, n))
P = np.array([a[1] for a in allp]); N = np.array([a[2] for a in allp])
print("n", len(allp), "time", round(time.time()-t0,1))
print("pad min", np.round(P.min(0),3), "max", np.round(P.max(0),3))
# for x_h in 0.04..0.075, show y,z range and normals
m = (P[:,0]>0.04)&(P[:,0]<0.075)
print("deep count", m.sum(), "y range", np.round(P[m,1].min(),3), np.round(P[m,1].max(),3), "z range", np.round(P[m,2].min(),3), np.round(P[m,2].max(),3))
m2 = m & (P[:,1]<0.04)
print("deep & y<0.04:", m2.sum())
idx = np.where(m2)[0]
# sort by normal z
idx = idx[np.argsort(-N[idx,2])]
for i in idx[:25]:
    print(np.round(allp[i][0],2), np.round(P[i],3), np.round(N[i],2))
# also best normals overall toward +z_h with y<0.04
m3 = (P[:,1]<0.04)&(N[:,2]>0.5)
print("y<0.04 & n_z>0.5:", m3.sum())
idx = np.where(m3)[0]; idx = idx[np.argsort(-P[idx,0])]
for i in idx[:15]:
    print(np.round(allp[i][0],2), np.round(P[i],3), np.round(N[i],2))

