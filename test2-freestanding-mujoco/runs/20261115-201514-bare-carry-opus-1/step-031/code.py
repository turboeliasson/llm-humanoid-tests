import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
if 'def upper_ff' not in w:
    w=w.replace("class Shuffler:", r'''UPPER_J=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']+[s+j for s in ['left_','right_'] for j in ['shoulder_pitch_joint','shoulder_roll_joint','shoulder_yaw_joint','elbow_joint','wrist_roll_joint','wrist_pitch_joint']]
_LEGSET=set(ctl.PATH['left_'][1:]+ctl.PATH['right_'][1:]+['pelvis'])
UPPER_LINKS=[n for n in kin.ORDER if n not in _LEGSET]
def _upV(q,R):
    T=kin.fk(q,(0,0,0),R); V=0.0
    for n in UPPER_LINKS:
        Rl,p=T[n]; V+=kin.LINKS[n]['mass_kg']*9.81*(p+Rl@np.array(kin.LINKS[n]['com_in_link']))[2]
    return V
def upper_ff(o):
    q=dict(o['joint_pos']); R=kin.qmat(o['imu']['quat_wxyz']); V0=_upV(q,R); tau={}
    for j in UPPER_J:
        q[j]+=1e-4; tau[j]=(_upV(q,R)-V0)/1e-4; q[j]-=1e-4
    return tau
class Shuffler:''')
    w=w.replace("            tau=leg_ff(o) if self.ff else {}\n",
                "            tau=leg_ff(o) if self.ff else {}\n            if getattr(self,'uff',True):\n                if i%3==0 or not hasattr(self,'_uff'): self._uff=upper_ff(o)\n                tau.update(self._uff)\n")
    open('walk.py','w').write(w)
t=open('task.py').read()
if 'def table_ok' not in t:
    t=t.replace("def pinch_actual(", r'''def table_ok(S, qup):
    q=dict(S.P.q); q.update(qup)
    P=walk.Posture(q,S.P.pel.copy()); P.solve(S.feet,S._lastcom,S.pelz,iters=4)
    T=kin.fk(P.q,P.pel,np.eye(3)); worst=9
    for n in ['left_elbow_link','right_elbow_link','left_wrist_roll_link','right_wrist_roll_link','left_wrist_yaw_link','right_wrist_yaw_link']:
        p=T[n][1]
        if p[0]>0.25 and abs(p[1])<0.5: worst=min(worst,p[2]-1.0)
    return worst
def pinch_actual(''')
    open('task.py','w').write(t)
import task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
robot.reset()
o=robot.observe(); print('reset t',o['time'])
ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
o=ctl.run(ctl.Ctl(),o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=task.load_session(o,pelz=1.0)
for i in range(50):
    S.pelz=1.0085+(1.0-1.0085)*(i+1)/50
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
o,ok=task.move_upper(S,o,{'head_pitch_joint':0.45},50,every=0)
print('settled F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'p',o['imu']['pitch'],'tau sample',{k:round(v,1) for k,v in S._uff.items() if abs(v)>2})
cube,rgb=task.detect(o); robot.show(rgb,'start'); print('cube',cube)
c=cube['center']
H=manip.load_hands()
fj=[j for j in robot.JOINTS if j.startswith('rh_')]
robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
side='right'; d=[1,0,0]
sd=dict(o['joint_pos']); sd.update(S.extra)
def K(p, hand, seed):
    q,pe=task.kf(S,side,p,d,hand,H,seed); tm=task.table_ok(S,q)
    if pe>0.006 or tm<0.03: print('WARN kf err',round(pe,4),'table margin',round(tm,3),p.round(3))
    s2=dict(seed); s2.update(q); return q,s2,(pe<0.01 and tm>0.02)
def stat(tag):
    print(tag,'t',round(o['time'],2),'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'r',round(o['imu']['roll'],3),'p',round(o['imu']['pitch'],3),'touch',{k:v for k,v in o['touch']['right'].items() if v>0})
def bail(msg):
    print('BAIL:',msg); 
    global o
    o,_=task.move_upper(S,o,{},25,every=0); print('t',o['time']); raise SystemExit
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
tch=o['touch']['right']
if tch['thumb']<1 or (tch['index']+tch['middle'])<1: bail('grasp failed')
qL,sd,g=K(c+[0,0,0.10]+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qL,90,every=0); stat('lifted')
place=np.array([c[0],0.08,c[2]])
qP,sd,g=K(place+[0,0,0.10]+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qP,120,every=0); o,ok=task.move_upper(S,o,qP,15,every=0); stat('over place')
act=task.pinch_actual(o,side,H); res=(place+[0,0,0.10])-act; print('place residual',res.round(4)); d3=delta2+np.clip(res,-0.02,0.02)
qP2,sd,g=K(place+[0,0,0.015]+d3,'squeeze',sd)
o,ok=task.move_upper(S,o,qP2,90,every=0); o,ok=task.move_upper(S,o,qP2,10,every=0); stat('lowered')
o,ok=task.move_upper(S,o,H[side]['open']['q'],30,every=0); stat('released')
qU,sd,g=K(place+[0,0,0.13]+d3,'open',sd)
o,ok=task.move_upper(S,o,qU,75,every=0); stat('up')
qR,sd,g=K(np.array([0.18,-0.25,1.20]),'open',sd)
o,ok=task.move_upper(S,o,qR,100,every=0); stat('retract-wp')
rest={'right_shoulder_pitch_joint':0.35,'right_shoulder_roll_joint':-0.18,'right_shoulder_yaw_joint':0.0,'right_elbow_joint':0.87,'right_wrist_roll_joint':0.0,'right_wrist_pitch_joint':0.0,'right_wrist_yaw_joint':0.0,'waist_yaw_joint':0.0,'waist_pitch_joint':0.0}
rest.update({k:0.0 for k in fj})
o,ok=task.move_upper(S,o,rest,100,every=0); o,ok=task.move_upper(S,o,{},25,every=0); stat('rest')
cube,rgb=task.detect(o); robot.show(rgb,'after place'); print('cube now',cube)
if cube is not None: json.dump({'cube':list(cube['center']),'yaw':float(cube['yaw'])},open('cube.json','w'))
print('ok',ok,'t',o['time'])

