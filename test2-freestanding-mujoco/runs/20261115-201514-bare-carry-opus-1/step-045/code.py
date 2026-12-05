import os, sys
sys.path.insert(0, os.getcwd())
import seq, task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
H=manip.load_hands()
o=robot.observe()
qb={j:0.0 for j in robot.JOINTS}; qb.update(walk.nominal(o)); qb.update(H['left']['squeeze']['q']); qb['waist_roll_joint']=-0.25; qb['head_pitch_joint']=0.45
def pinch(T): return (kin.point(T,'left_thumb_tip')+kin.point(T,'left_index_tip'))/2
base=np.array([-0.04,0.0,0.98])
def cfg(e,p,wr,phi):
    q=dict(qb); q.update({'left_shoulder_pitch_joint':p,'left_shoulder_roll_joint':phi,'left_shoulder_yaw_joint':0.0,'left_elbow_joint':e,'left_wrist_roll_joint':wr,'left_wrist_pitch_joint':0.0,'left_wrist_yaw_joint':0.0}); return q
best=None
for e in np.linspace(-0.9,3.0,40):
    T=kin.fk(cfg(e,0,0,1.2),base,np.eye(3)); dd=np.linalg.norm(pinch(T)-T['left_shoulder_roll_link'][1])
    if best is None or dd>best[0]: best=(dd,e)
e_s=float(best[1]); print('straight elbow',round(e_s,3),'reach',round(best[0],3))
best=None
for p in np.linspace(-1.2,1.2,49):
    T=kin.fk(cfg(e_s,p,0,1.2),base,np.eye(3)); x=pinch(T)[0]
    if best is None or abs(x+0.02)<best[0]: best=(abs(x+0.02),p)
p_s=float(best[1]); print('shoulder pitch',round(p_s,3))
best=None
for wr in np.linspace(-2.5,2.5,21):
    T1=kin.fk(cfg(e_s,p_s,wr,1.2),base,np.eye(3)); T2=kin.fk(cfg(e_s,p_s,wr,1.21),base,np.eye(3))
    tau=(pinch(T2)-pinch(T1))/0.01; n=-T1['left_wrist_yaw_link'][0][:,1]
    s=n@tau/np.linalg.norm(tau)
    if best is None or s<best[0]: best=(s,wr)
wr_s=float(best[1]); print('wrist roll',round(wr_s,3),'n.tau',round(best[0],3))
def land(p,v,zl=0.86):
    a=4.905; disc=v[2]**2+4*a*(p[2]-zl)
    if disc<0: return (-9.0,0.0)
    t=(v[2]+np.sqrt(disc))/(2*a); return (p[1]+v[1]*t, p[0]+v[0]*t)
for phi in np.linspace(0.4,2.2,10):
    T1=kin.fk(cfg(e_s,p_s,wr_s,phi),base,np.eye(3)); T2=kin.fk(cfg(e_s,p_s,wr_s,phi+0.01),base,np.eye(3))
    pp=pinch(T1); tg=(pinch(T2)-pp)/0.01
    print('phi',round(phi,2),'pinch',pp.round(3),'land y,x for omega 3/4/5:',[tuple(np.round(land(pp,tg*om),2)) for om in [3,4,5]])
json.dump({'e':e_s,'p':p_s,'wr':wr_s},open('throwcfg.json','w'))

