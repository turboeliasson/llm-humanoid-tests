from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import itertools, time
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"])
T = kin.fk(q0, "right_hand_C_MC"); R = T[:3,:3]; p = T[:3,3]
def H(qq, ln, off=(0,0,0)):
    Tl = kin.fk(qq, ln); return R.T @ (Tl[:3,:3]@np.array(off)+Tl[:3,3]-p), R.T@Tl[:3,:3]
def seg_pts(a,b,n=5): return [a+(b-a)*s for s in np.linspace(0,1,n)]
def finger_geom(qq,f):
    pp,_=H(qq,f"right_{f}_PP"); mp,_=H(qq,f"right_{f}_MP"); dp,Rd=H(qq,f"right_{f}_DP")
    pad = dp + Rd@np.array(PAD_POINT[f]); tip = dp + Rd@np.array([0.022,0,0])
    return pad, Rd[:,1], np.array(seg_pts(pp,mp)+seg_pts(mp,dp)), np.array(seg_pts(dp,tip,3))
def thumb_geom(qq):
    pp,_=H(qq,"right_thumb_PP"); dp,Rd=H(qq,"right_thumb_DP")
    pad = dp + Rd@np.array(PAD_POINT["thumb"]); tip = dp + Rd@np.array([0.026,0,0])
    return pad, Rd[:,1], np.array(seg_pts(pp,dp)), np.array(seg_pts(dp,tip,3))
RAD=0.008
def box_pen(pts, lo, hi, rad):
    d_out = np.maximum(np.maximum(lo-pts, pts-hi),0)
    outside = np.linalg.norm(d_out,axis=1)
    inside = np.all((pts>lo)&(pts<hi),axis=1)
    inner = np.min(np.minimum(pts-lo, hi-pts),axis=1)
    return np.where(inside, inner+rad, rad-outside)
qq=dict(q0); FG=[]
for m in np.arange(0,1.3,0.1):
  for pi in np.arange(0.2,1.75,0.1):
    for d in np.arange(0,1.35,0.15):
      qq["right_middle_MCP_FE"]=m; qq["right_middle_PIP"]=pi; qq["right_middle_DIP"]=d
      FG.append(((m,pi,d),)+finger_geom(qq,"middle"))
qq=dict(q0); TG=[]
for cfe in np.arange(0.9,1.9,0.1):
  for caa in [-0.3,-0.15,0,0.15,0.3]:
    for mfe in np.arange(-0.5,1.0,0.1):
      for maa in [-0.3,-0.15,0,0.15,0.3]:
        for ip in [0,0.25,0.5]:
          qq["right_thumb_CMC_FE"]=cfe; qq["right_thumb_CMC_AA"]=caa; qq["right_thumb_MCP_FE"]=mfe; qq["right_thumb_MCP_AA"]=maa; qq["right_thumb_IP"]=ip
          TG.append(((cfe,caa,mfe,maa,ip),)+thumb_geom(qq))
pc=np.array([0.025,0.01,0.045])
lim=kin.limits
def margin_ok(names, vals, m=0.12):
    return all(lim[n][0]+m <= v <= lim[n][1]-m for n,v in zip(names,vals))
for phd in [0,10,20,30]:
    ph=np.radians(phd)
    Rw = np.stack([np.array([-np.sin(ph),0,np.cos(ph)]),np.array([0,1,0]),np.array([-np.cos(ph),0,-np.sin(ph)])])
    F=[(g[0],Rw@g[1],Rw@g[2],g[3]@Rw.T,g[4]@Rw.T) for g in FG]
    F=[f for f in F if f[2][0]<-0.8]
    Tt=[(g[0],Rw@g[1],Rw@g[2],g[3]@Rw.T,g[4]@Rw.T) for g in TG if margin_ok(HAND_JOINTS["right"]["thumb"], g[0], 0.1)]
    Tt=[t for t in Tt if t[2][0]>0.65 and abs(t[1][1]-0.0)<0.015]
    palm=Rw@pc
    TP=np.array([t[1] for t in Tt]); best=[]
    for fg in F:
        fpad=fg[1]; xf=fpad[0]+0.002
        cand=np.where((np.abs(TP[:,0]-(xf-0.052))<0.004)&(np.abs(TP[:,2]-fpad[2])<0.012))[0]
        for i in cand:
            tg=Tt[i]; tpad=tg[1]
            zmid=(fpad[2]+tpad[2])/2; top=zmid+0.025; bot=zmid-0.025
            lo=np.array([xf-0.05,-0.025,bot]); hi=np.array([xf,0.025,top])
            if box_pen(fg[3],lo,hi,RAD).max()>0.002: continue
            if box_pen(tg[3],lo,hi,RAD).max()>0.002: continue
            allp=np.vstack([fg[3],fg[4],tg[3],tg[4]])
            if allp[:,2].min()-RAD < bot+0.002 or min(fpad[2],tpad[2])<bot+0.012: continue
            gap = palm[2]-top
            cost = gap*30 - 2*tg[2][0] + fg[2][0] + 10*abs(fpad[2]-zmid)
            best.append((cost,gap,fg,tg,xf,zmid))
    best.sort(key=lambda b:b[0])
    print(f"phi {phd}: F {len(F)} T {len(Tt)} combos {len(best)}")
    for b in best[:3]:
        cost,gap,fg,tg,xf,zmid=b
        print(f"  cost {cost:.2f} gap {gap:.3f} | mid {np.round(fg[0],2)} pad {np.round(fg[1],3)} n {np.round(fg[2],2)} | thumb {np.round(tg[0],2)} pad {np.round(tg[1],3)} n {np.round(tg[2],2)} | cube ctr {np.round([xf-0.025,0.0,zmid],3)}")
print("time", round(time.time()-t0,1))

