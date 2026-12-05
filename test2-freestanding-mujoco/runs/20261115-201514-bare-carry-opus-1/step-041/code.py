import os, sys
sys.path.insert(0, os.getcwd())
code=r'''
import numpy as np, json, task, walk, ctl, kin, cam, manip, plan
from robot_sdk import robot
def pick(S, o, side, c, d, H, after_lift_dz=0.10, log=print):
    sd=dict(o['joint_pos']); sd.update(S.extra)
    def K(p, hand, seed):
        q,pe=task.kf(S,side,p,d,hand,H,seed); tm=task.table_ok(S,q)
        s2=dict(seed); s2.update(q); return q,s2,(pe<0.01 and tm>0.02),pe,tm
    qA,sd,g,pe,tm=K(c+[0,0,0.12],'open',sd)
    if not g: log('A infeasible',pe,tm); return o,False,None
    o,ok=task.move_upper(S,o,qA,150,every=0); o,ok=task.move_upper(S,o,qA,20,every=0)
    act=task.pinch_actual(o,side,H); delta=(c+[0,0,0.12])-act; log(side,'delta A',delta.round(4))
    if np.linalg.norm(delta)>0.04 or not ok: return o,False,None
    qA2,sd,g,_,_=K(c+[0,0,0.12]+delta,'open',sd)
    o,ok=task.move_upper(S,o,qA2,50,every=0); o,ok=task.move_upper(S,o,qA2,15,every=0)
    act=task.pinch_actual(o,side,H); res=(c+[0,0,0.12])-act; delta2=delta+res; log('residual',res.round(4))
    if np.linalg.norm(res)>0.02: return o,False,None
    for dz in [0.08,0.04,0.015,0.003]:
        qk,sd,g,_,_=K(c+[0,0,dz]+delta2,'open',sd)
        o,ok=task.move_upper(S,o,qk,40,every=0)
    o,ok=task.move_upper(S,o,qk,15,every=0)
    o,ok=task.move_upper(S,o,H[side]['squeeze']['q'],50,every=0); o,ok=task.move_upper(S,o,{},20,every=0)
    tch=o['touch'][side]; log(side,'touch closed',tch)
    if tch['thumb']<1 or (tch['index']+tch['middle'])<1: return o,False,None
    qL,sd,g,_,_=K(c+[0,0,after_lift_dz]+delta2,'squeeze',sd)
    o,ok=task.move_upper(S,o,qL,90,every=0)
    log(side,'lifted touch',o['touch'][side],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'])
    return o,True,(sd,delta2,K)
'''
open('seq.py','w').write(code)
import seq, task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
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
H=manip.load_hands()
for pre in ['rh_','lh_']:
    fj=[j for j in robot.JOINTS if j.startswith(pre)]
    robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
cube,rgb=task.detect(o); print('cube',cube['center'].round(4),'yaw',round(cube['yaw'],3))
c=cube['center']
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
cube,rgb=task.detect(o); print('placed cube',None if cube is None else (cube['center'].round(4),round(cube['yaw'],3)))
if cube is None: raise SystemExit
c2=cube['center']; yaw=cube['yaw']
o,ok,st=seq.pick(S,o,'left',c2,[np.cos(yaw),np.sin(yaw),0],H)
if not ok: print('left pick failed'); raise SystemExit
sd,delta2,K=st
qC,sd,g,_,_=K(np.array([0.22,0.24,1.16])+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qC,120,every=0); o,ok=task.move_upper(S,o,{},25,every=0)
print('carry touch',o['touch']['left'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'])
cube,rgb=task.detect(o); robot.show(rgb,'carry'); print('cube seen',None if cube is None else cube['center'].round(3))
json.dump({'carry_upper':S.extra,'delta2':list(delta2)},open('carry.json','w'))
print('t',o['time'])

