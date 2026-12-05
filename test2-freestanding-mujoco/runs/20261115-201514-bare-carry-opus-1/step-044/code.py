import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
w=w.replace("            self.P.q.update(self.extra)\n","            self.P.q.update(getattr(self,'plan_upper',None) or self.extra)\n")
open('walk.py','w').write(w)
import seq, task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
H=manip.load_hands()
o=robot.observe()
# ---------- offline arm config for throw
qb={j:0.0 for j in robot.JOINTS}; qb.update(H['left']['squeeze']['q']); qb.update(walk.nominal(o)); qb.update(H['left']['squeeze']['q']); qb['waist_roll_joint']=-0.25
def pinch(T): return (kin.point(T,'left_thumb_tip')+kin.point(T,'left_index_tip'))/2
base=np.array([-0.04,0.0,0.98])
def cfg(e,p,wr,phi):
    q=dict(qb); q.update({'left_shoulder_pitch_joint':p,'left_shoulder_roll_joint':phi,'left_shoulder_yaw_joint':0.0,'left_elbow_joint':e,'left_wrist_roll_joint':wr,'left_wrist_pitch_joint':0.0,'left_wrist_yaw_joint':0.0}); return q
best=None
for e in np.linspace(-0.9,1.6,26):
    T=kin.fk(cfg(e,0,0,1.2),base,np.eye(3)); dd=np.linalg.norm(pinch(T)-T['left_shoulder_roll_link'][1])
    if best is None or dd>best[0]: best=(dd,e)
e_s=best[1]; print('straight elbow',round(e_s,3),'reach',round(best[0],3))
best=None
for p in np.linspace(-1.0,1.0,41):
    T=kin.fk(cfg(e_s,p,0,1.2),base,np.eye(3)); x=pinch(T)[0]
    if best is None or abs(x+0.02)<best[0]: best=(abs(x+0.02),p)
p_s=best[1]; print('shoulder pitch',round(p_s,3))
best=None
for wr in np.linspace(-2.5,2.5,21):
    T1=kin.fk(cfg(e_s,p_s,wr,1.2),base,np.eye(3)); T2=kin.fk(cfg(e_s,p_s,wr,1.21),base,np.eye(3))
    tau=(pinch(T2)-pinch(T1))/0.01; n=-T1['left_wrist_yaw_link'][0][:,1]
    s=n@tau/np.linalg.norm(tau)
    if best is None or s<best[0]: best=(s,wr)
wr_s=best[1]; print('wrist roll',round(wr_s,3),'n.tau',round(best[0],3))
arc=[]
for phi in np.linspace(0.4,2.2,10):
    T1=kin.fk(cfg(e_s,p_s,wr_s,phi),base,np.eye(3)); T2=kin.fk(cfg(e_s,p_s,wr_s,phi+0.01),base,np.eye(3))
    arc.append((phi,pinch(T1),(pinch(T2)-pinch(T1))/0.01))
def land(p,v,zl=0.86):
    a=4.905; disc=v[2]**2+4*a*(p[2]-zl)
    if disc<0: return -9
    t=(v[2]+np.sqrt(disc))/(2*a); return p[1]+v[1]*t, p[0]+v[0]*t
for phi,pp,tg in arc:
    print('phi',round(phi,2),'pinch',pp.round(3),'land y for omega 3/4/5:',[round(land(pp,tg*om)[0],2) for om in [3,4,5]])
json.dump({'e':e_s,'p':p_s,'wr':wr_s},open('throwcfg.json','w'))
# ---------- reset + manipulation
ctl.set_yaw0(0.0)
json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
robot.reset()
o=robot.observe(); print('reset t',o['time'])
ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
o=ctl.run(ctl.Ctl(),o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=task.load_session(o,pelz=1.0085); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}; S.copservo=None; S.C.ref=None
for i in range(50):
    S.pelz=1.0085+(1.0-1.0085)*(i+1)/50
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
o,ok=task.move_upper(S,o,{'head_pitch_joint':0.45},50,every=0)
for pre in ['rh_','lh_']:
    fj=[j for j in robot.JOINTS if j.startswith(pre)]
    robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
cube,rgb=task.detect(o); c=cube['center']; print('cube',c.round(4))
o,ok,st=seq.pick(S,o,'right',c,[1,0,0],H)
if not ok: print('right pick failed'); raise SystemExit
sd,delta2,K=st
place=np.array([c[0],0.08,c[2]])
qP,sd,g,_,_=K(place+[0,0,0.10]+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qP,120,every=0); o,ok=task.move_upper(S,o,qP,15,every=0)
act=task.pinch_actual(o,'right',H); res=(place+[0,0,0.10])-act; d3=delta2+np.clip(res,-0.02,0.02)
qP2,sd,g,_,_=K(place+[0,0,0.015]+d3,'squeeze',sd)
o,ok=task.move_upper(S,o,qP2,90,every=0); o,ok=task.move_upper(S,o,qP2,10,every=0)
o,ok=task.move_upper(S,o,H['right']['open']['q'],30,every=0)
qU,sd,g,_,_=K(place+[0,0,0.13]+d3,'open',sd); o,ok=task.move_upper(S,o,qU,75,every=0)
qR,sd,g,_,_=K(np.array([0.18,-0.25,1.20]),'open',sd); o,ok=task.move_upper(S,o,qR,100,every=0)
rest={'right_shoulder_pitch_joint':0.35,'right_shoulder_roll_joint':-0.18,'right_shoulder_yaw_joint':0.0,'right_elbow_joint':0.87,'right_wrist_roll_joint':0.0,'right_wrist_pitch_joint':0.0,'right_wrist_yaw_joint':0.0,'waist_yaw_joint':0.0,'waist_pitch_joint':0.0}
rest.update({k:0.0 for k in robot.JOINTS if k.startswith('rh_')})
o,ok=task.move_upper(S,o,rest,100,every=0); o,ok=task.move_upper(S,o,{},25,every=0)
cube,rgb=task.detect(o)
if cube is None: print('cube lost'); raise SystemExit
c2=cube['center']; yaw=cube['yaw']; print('placed',c2.round(3))
o,ok,st=seq.pick(S,o,'left',c2,[np.cos(yaw),np.sin(yaw),0],H)
if not ok: print('left pick failed'); raise SystemExit
sd,delta2,K=st
qC,sd,g,_,_=K(np.array([0.22,0.24,1.16])+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qC,120,every=0); o,ok=task.move_upper(S,o,{},25,every=0)
json.dump({'carry_upper':S.extra,'delta2':list(delta2)},open('carry.json','w'))
print('carry touch',o['touch']['left'],'t',o['time'])

