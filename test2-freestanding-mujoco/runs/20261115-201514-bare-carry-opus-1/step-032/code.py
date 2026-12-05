import os, sys
sys.path.insert(0, os.getcwd())
import task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
o=robot.observe()
H=manip.load_hands()
S=task.load_session(o,pelz=1.0); S.every=0
fj=[j for j in robot.JOINTS if j.startswith('lh_')]
robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
cj=json.load(open('cube.json')); c=np.array(cj['cube']); yaw=cj['yaw']
side='left'; d=[np.cos(yaw),np.sin(yaw),0]
sd=dict(o['joint_pos']); sd.update(S.extra)
def K(p, hand, seed):
    q,pe=task.kf(S,side,p,d,hand,H,seed); tm=task.table_ok(S,q)
    if pe>0.006 or tm<0.03: print('WARN kf err',round(pe,4),'table margin',round(tm,3),np.round(p,3))
    s2=dict(seed); s2.update(q); return q,s2,(pe<0.01 and tm>0.02)
def stat(tag):
    print(tag,'t',round(o['time'],2),'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'r',round(o['imu']['roll'],3),'p',round(o['imu']['pitch'],3),'touch',{k:v for k,v in o['touch']['left'].items() if v>0})
def bail(msg):
    global o
    print('BAIL:',msg); o,_=task.move_upper(S,o,{},25,every=0); print('t',o['time']); raise SystemExit
qA,sd,g=K(c+[0,0,0.12],'open',sd)
if not g: bail('A infeasible')
o,ok=task.move_upper(S,o,qA,150,every=0); o,ok=task.move_upper(S,o,qA,20,every=0); stat('A')
act=task.pinch_actual(o,side,H); delta=(c+[0,0,0.12])-act; print('delta A',delta.round(4))
if np.linalg.norm(delta)>0.04 or not ok: bail('large delta')
qA2,sd,g=K(c+[0,0,0.12]+delta,'open',sd)
o,ok=task.move_upper(S,o,qA2,50,every=0); o,ok=task.move_upper(S,o,qA2,15,every=0)
act=task.pinch_actual(o,side,H); res=(c+[0,0,0.12])-act; delta2=delta+res; print('residual',res.round(4))
if np.linalg.norm(res)>0.02: bail('residual')
for dz in [0.08,0.04,0.015,0.003]:
    qk,sd,g=K(c+[0,0,dz]+delta2,'open',sd)
    o,ok=task.move_upper(S,o,qk,40,every=0)
o,ok=task.move_upper(S,o,qk,15,every=0)
act=task.pinch_actual(o,side,H); print('at grasp err',(c+[0,0,0.003]-act).round(4)); stat('B')
o,ok=task.move_upper(S,o,H[side]['squeeze']['q'],50,every=0); o,ok=task.move_upper(S,o,{},20,every=0); stat('closed')
tch=o['touch']['left']
if tch['thumb']<1 or (tch['index']+tch['middle'])<1: bail('grasp failed')
qL,sd,g=K(c+[0,0,0.10]+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qL,90,every=0); stat('lifted')
carry=np.array([0.22,0.24,1.16])
qC,sd,g=K(carry+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qC,120,every=0); o,ok=task.move_upper(S,o,{},25,every=0); stat('carry')
cube,rgb=task.detect(o); robot.show(rgb,'carry'); print('cube seen',cube)
json.dump({'carry_upper':S.extra,'delta2':list(delta2)},open('carry.json','w'))
print('t',o['time'])
# ---- offline: drop pose reach vs pelvis y
q0=dict(S.P.q); q0.update(S.extra)
for P in [0.40,0.48,0.56]:
    feet={'left_':(np.array([0.0,P+0.10,0.0]),np.eye(3)),'right_':(np.array([0.0,P-0.10,0.0]),np.eye(3))}
    tgt=np.array([0.0,1.30,1.05])
    T0=kin.fk(q0,(0,0,1.0),np.eye(3))
    tasks=[('pos','left_thumb_tip',tgt+np.array([0,-0.02,0]),1.0),('pos','left_index_tip',tgt+np.array([0,0.02,0]),1.0),('jnt','waist_roll_joint',0.0,0.01),('jnt','waist_pitch_joint',0.0,0.02),('jnt','waist_yaw_joint',0.0,0.02)]
    free=plan.armj('left_')+['waist_yaw_joint','waist_pitch_joint','waist_roll_joint']
    q,pel,err=plan.wb(q0,feet,0.96,np.eye(3),[0.0,P],tasks,free,iters=3)
    T=kin.fk(q,pel,np.eye(3)); pt=kin.point(T,'left_thumb_tip'); pi=kin.point(T,'left_index_tip')
    print('P',P,'pel',pel.round(3),'pinch',((pt+pi)/2).round(3),{k:round(q[k],2) for k in free})

