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
TH=[]
for cfe in np.arange(0.2,1.8,0.12):
  for caa in [-0.25,0,0.25]:
    for mfe in np.arange(-0.4,1.3,0.15):
      for maa in [-0.2,0,0.2]:
        for ip in np.arange(0,1.6,0.2):
          qq["right_thumb_CMC_FE"]=cfe; qq["right_thumb_CMC_AA"]=caa; qq["right_thumb_MCP_FE"]=mfe; qq["right_thumb_MCP_AA"]=maa; qq["right_thumb_IP"]=ip
          pt,n = padh(qq,"thumb"); TH.append(((cfe,caa,mfe,maa,ip),pt,n))
qq = dict(q0)
FI=[]
for m in np.arange(0,1.5,0.1):
  for pi in np.arange(0,1.7,0.1):
    for d in np.arange(0,1.3,0.15):
      qq["right_middle_MCP_FE"]=m; qq["right_middle_PIP"]=pi; qq["right_middle_DIP"]=d
      pt,n = padh(qq,"middle"); FI.append(((m,pi,d),pt,n))
print("grids", len(TH), len(FI), round(time.time()-t0,1))
TP=np.array([t[1] for t in TH]); TN=np.array([t[2] for t in TH])
FP=np.array([t[1] for t in FI]); FN=np.array([t[2] for t in FI])
pc = np.array([0.025,0.01,0.045])
for phd in [0,15,30,40,50,60]:
    ph=np.radians(phd)
    xw=np.array([-np.sin(ph),0,np.cos(ph)]); zw=np.array([-np.cos(ph),0,-np.sin(ph)])
    tm = (TN@xw>0.65)&(np.abs(TP[:,1]-0.01)<0.02)
    fm = (FN@(-xw)>0.65)
    if tm.sum()==0 or fm.sum()==0:
        print(phd, "no cand", tm.sum(), fm.sum()); continue
    tu=TP[tm]@xw; th_=TP[tm]@zw; fu=FP[fm]@xw; fh=FP[fm]@zw
    up=pc@xw; hp=pc@zw
    best=[]
    ti=np.where(tm)[0]; fi=np.where(fm)[0]
    for a,i in enumerate(ti):
        # finger pads 0.05 ahead in u, same height
        du = fu - tu[a] - 0.048
        dh = fh - th_[a]
        palm_h = hp - th_[a]   # palm center height above thumb pad (want ~0.03)
        cost = (du/0.004)**2 + (dh/0.008)**2 + ((palm_h-0.03)/0.01)**2
        j=np.argmin(cost); best.append((cost[j], i, fi[j], palm_h, (up-tu[a])))
    best.sort(key=lambda b:b[0])
    print(f"phi {phd}: thumbcands {tm.sum()} fingercands {fm.sum()}")
    for b in best[:4]:
        i,j=b[1],b[2]
        print("  cost %.2f thumb %s pad %s n %s | mid %s pad %s n %s | palm_h %.3f palm_u-thumb_u %.3f"%(b[0], np.round(TH[i][0],2), np.round(TP[i],3), np.round(TN[i],2), np.round(FI[j][0],2), np.round(FP[j],3), np.round(FN[j],2), b[3], b[4]))
print("time", round(time.time()-t0,1))

