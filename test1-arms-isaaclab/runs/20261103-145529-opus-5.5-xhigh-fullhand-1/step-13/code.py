from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import time
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"])
lim = kin.limits
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("cube", cube)
T = kin.fk(q0, "right_hand_C_MC"); R0 = T[:3,:3]; p0 = T[:3,3]
def H(qq, ln, off=(0,0,0)):
    Tl = kin.fk(qq, ln); return R0.T @ (Tl[:3,:3]@np.array(off)+Tl[:3,3]-p0), R0.T@Tl[:3,:3]
ph=np.radians(20)
Rw = np.stack([[-np.sin(ph),0,np.cos(ph)],[0,1,0],[-np.cos(ph),0,-np.sin(ph)]])  # hand->(fwd,left,up)
TJ = HAND_JOINTS["right"]["thumb"]
def thumb_pad(vals):
    qq=dict(q0); qq.update(dict(zip(TJ,vals)))
    dp,Rd=H(qq,"right_thumb_DP"); pad=dp+Rd@np.array(PAD_POINT["thumb"])
    return Rw@pad, Rw@Rd[:,1]
# refine thumb: pad normal ~ +fwd, keep margins 0.15
best=None
for cfe in np.arange(1.5,1.771,0.03):
  for caa in np.arange(-0.15,0.2,0.05):
    for mfe in np.arange(-0.37,0.2,0.04):
      for maa in np.arange(-0.19,0.2,0.05):
        for ip in [0.15,0.25,0.35,0.5]:
          pad,n=thumb_pad((cfe,caa,mfe,maa,ip))
          if abs(pad[1])>0.01: continue
          sc = n[0] - 0.3*abs(n[1])
          if best is None or sc>best[0]: best=(sc,(cfe,caa,mfe,maa,ip),pad,n)
print("thumb best", np.round(best[1],3), "pad", np.round(best[2],4), "n", np.round(best[3],3))
thumb_final=np.array(best[1]); tpad=best[2]
FJ = {f:HAND_JOINTS["right"][f] for f in ["index","middle","ring","pinky"]}
def fpad(f, m,pi,d, aa=0.0, cmc=None):
    qq=dict(q0); j=FJ[f]
    if f=="pinky":
        qq[j[0]]= cmc if cmc is not None else q0[j[0]]; j=j[1:]
    qq[j[0]]=m; qq[j[1]]=aa; qq[j[2]]=pi; qq[j[3]]=d
    dp,Rd=H(qq,f"right_{f}_DP"); pad=dp+Rd@np.array(PAD_POINT[f])
    return Rw@pad, Rw@Rd[:,1]
mp,mn=fpad("middle",0.4,0.8,0.15)
print("middle final pad", np.round(mp,4), "n", np.round(mn,3))
# cube center rel hand base (fwd,left,up): between thumb pad and middle pad, gap 0.05 minus squeeze 4mm
sep = mp[0]-tpad[0]
print("thumb-mid separation fwd", round(sep,4), "height diff", round(mp[2]-tpad[2],4))
# choose middle MCP so separation = 0.046
for m in np.arange(0.2,0.7,0.02):
    pp,_=fpad("middle",m,0.8,0.15)
    if pp[0]-tpad[0] <= 0.046: break
print("chosen middle MCP", round(m,2), "pad", np.round(pp,4))
c_rel = np.array([(pp[0]+tpad[0])/2, 0.0, (pp[2]+tpad[2])/2])
print("cube ctr rel hand base", np.round(c_rel,4))
for f,aa in [("index",0.1),("ring",-0.03),("pinky",-0.1)]:
    pp2,n2=fpad(f,m,0.8,0.15,aa)
    print(f, "pad at final", np.round(pp2-c_rel,4), "n", np.round(n2,2))
# palm and finger open check
pc = Rw@np.array([0.025,0.01,0.045])
print("palm ctr rel cube top: dz", round(pc[2]-(c_rel[2]+0.025),4), "dfwd", round(pc[0]-c_rel[0],4))
np.save("/tmp/plan_dummy.npy", np.zeros(1)) if False else None
print("time", round(time.time()-t0,1))

