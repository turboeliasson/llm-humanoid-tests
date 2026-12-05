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
    pad = dp + Rd@np.array(PAD_POINT[f]); tip = dp + Rd@np.array([0.028,0,0])
    pts = seg_pts(pp,mp)+seg_pts(mp,dp)+seg_pts(dp,tip,4)
    return pad, Rd[:,1], np.array(pts)
def thumb_geom(qq):
    mc,_=H(qq,"right_thumb_MC"); pp,_=H(qq,"right_thumb_PP"); dp,Rd=H(qq,"right_thumb_DP")
    pad = dp + Rd@np.array(PAD_POINT["thumb"]); tip = dp + Rd@np.array([0.032,0,0])
    pts = seg_pts(pp,dp)+seg_pts(dp,tip,4)
    return pad, Rd[:,1], np.array(pts)
# finger grid (middle finger)
qq=dict(q0); FG=[]
for m in np.arange(0,1.3,0.1):
  for pi in np.arange(0.3,1.75,0.1):
    for d in np.arange(0,1.35,0.15):
      qq["right_middle_MCP_FE"]=m; qq["right_middle_PIP"]=pi; qq["right_middle_DIP"]=d
      pad,n,pts=finger_geom(qq,"middle"); FG.append(((m,pi,d),pad,n,pts))
qq=dict(q0); TG=[]
for cfe in np.arange(0.6,1.9,0.12):
  for caa in [-0.3,-0.15,0,0.15,0.3]:
    for mfe in np.arange(-0.5,1.0,0.12):
      for maa in [-0.3,-0.15,0,0.15,0.3]:
        for ip in [0,0.25,0.5,0.8]:
          qq["right_thumb_CMC_FE"]=cfe; qq["right_thumb_CMC_AA"]=caa; qq["right_thumb_MCP_FE"]=mfe; qq["right_thumb_MCP_AA"]=maa; qq["right_thumb_IP"]=ip
          pad,n,pts=thumb_geom(qq)
          if n[2]>0.2: TG.append(((cfe,caa,mfe,maa,ip),pad,n,pts))
print("grid sizes", len(FG), len(TG), round(time.time()-t0,1))
RAD=0.008
def box_pen(pts, lo, hi, rad):
    # penetration depth of spheres into box (positive = penetrating)
    d_out = np.maximum(lo-pts, pts-hi); d_out=np.maximum(d_out,0)
    outside = np.linalg.norm(d_out,axis=1)
    inside = np.all((pts>lo)&(pts<hi),axis=1)
    inner = np.min(np.minimum(pts-lo, hi-pts),axis=1)
    return np.where(inside, inner+rad, rad-outside)
results=[]
for t in [0.03,0.035,0.04,0.045,0.05,0.055]:
    table = t+0.05
    # fingers: pad x in [t+0.012, t+0.04]; far face zf = pad_z + 0.002 (squeeze)
    fc=[]
    for g in FG:
        pad,n,pts=g[1],g[2],g[3]
        if not (t+0.012<=pad[0]<=t+0.04) or n[2]>-0.3: continue
        if pts[:,0].max()+RAD > table-0.004: continue
        zf=pad[2]+0.002
        lo=np.array([t,-0.025,zf-0.05]); hi=np.array([t+0.05,0.025,zf])
        pen=box_pen(pts[:-4],lo,hi,RAD)  # exclude DP segment pts near pad
        if pen.max()>0.002: continue
        fc.append((g,zf))
    tc=[]
    for g in TG:
        pad,n,pts=g[1],g[2],g[3]
        if not (t+0.012<=pad[0]<=t+0.042): continue
        if pts[:,0].max()+RAD > table-0.003: continue
        if abs(pad[1]-0.005)>0.02: continue
        tc.append(g)
    best=None
    for fg,zf in fc:
        zn = zf-0.05
        lo=np.array([t,-0.025,zn]); hi=np.array([t+0.05,0.025,zf])
        for g in tc:
            if abs(g[1][2]-(zn-0.002))>0.004: continue
            pen=box_pen(g[3][:4],lo,hi,RAD)
            if pen.max()>0.002: continue
            score = g[2][2]  # thumb normal alignment
            if best is None or score>best[0]: best=(score,fg,zf,g)
    if best:
        s,fg,zf,g=best
        print(f"t={t}: fingers {len(fc)} thumbs {len(tc)} | best thumb n_z {s:.2f} q {np.round(g[0],2)} pad {np.round(g[1],3)} | mid q {np.round(fg[0],2)} pad {np.round(fg[1],3)} n {np.round(fg[2],2)} zf {zf:.3f}")
        results.append((t,best))
    else:
        print(f"t={t}: fingers {len(fc)} thumbs {len(tc)} | no combo")
print("time", round(time.time()-t0,1))

