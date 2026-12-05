import os, sys
sys.path.insert(0, os.getcwd())
import task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
o=robot.observe()
H=manip.load_hands()
S=task.load_session(o,pelz=0.96)
S.every=0
fj=[j for j in robot.JOINTS if j.startswith('rh_')]
robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
c=np.array(json.load(open('cube.json'))['cube'])
side='right'; d=[1,0,0]
seed=dict(o['joint_pos']); seed.update(S.extra)
def K(p, hand, seed):
    q,pe=task.kf(S,side,p,d,hand,H,seed)
    if pe>0.01: print('WARN kf err',pe,p)
    s2=dict(seed); s2.update(q); return q,s2
def stat(tag):
    print(tag,'t',round(o['time'],2),'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'r',round(o['imu']['roll'],3),'p',round(o['imu']['pitch'],3),'touch',o['touch']['right'])
qA,sd=K(c+[0,0,0.12],'open',seed)
o,ok=task.move_upper(S,o,qA,150,every=0); stat('A')
o,ok=task.move_upper(S,o,qA,20,every=0)
act=task.pinch_actual(o,side,H); delta=np.clip((c+[0,0,0.12])-act,-0.05,0.05); print('delta',delta.round(4))
qA2,sd=K(c+[0,0,0.12]+delta,'open',sd)
o,ok=task.move_upper(S,o,qA2,50,every=0); o,ok=task.move_upper(S,o,qA2,15,every=0)
act=task.pinch_actual(o,side,H); delta2=delta+((c+[0,0,0.12])-act); print('residual',((c+[0,0,0.12])-act).round(4))
for dz in [0.08,0.04,0.015,0.003]:
    qk,sd=K(c+[0,0,dz]+delta2,'open',sd)
    o,ok=task.move_upper(S,o,qk,40,every=0)
o,ok=task.move_upper(S,o,qk,15,every=0)
act=task.pinch_actual(o,side,H); print('at grasp err',(c+[0,0,0.003]-act).round(4)); stat('B')
o,ok=task.move_upper(S,o,H[side]['squeeze']['q'],50,every=0)
o,ok=task.move_upper(S,o,{},20,every=0); stat('closed')
tch=o['touch']['right']
if tch['thumb']<1 or (tch['index']+tch['middle'])<1:
    print('GRASP FAILED'); raise SystemExit
qL,sd=K(c+[0,0,0.10]+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qL,90,every=0); stat('lifted')
place=np.array([c[0],0.09,c[2]])
qP,sd=K(place+[0,0,0.10]+delta2,'squeeze',sd)
o,ok=task.move_upper(S,o,qP,120,every=0); o,ok=task.move_upper(S,o,qP,15,every=0); stat('over place')
act=task.pinch_actual(o,side,H); d3=delta2+((place+[0,0,0.10])-act); print('place residual',((place+[0,0,0.10])-act).round(4))
qP2,sd=K(place+[0,0,0.015]+d3,'squeeze',sd)
o,ok=task.move_upper(S,o,qP2,90,every=0); o,ok=task.move_upper(S,o,qP2,10,every=0); stat('lowered')
o,ok=task.move_upper(S,o,H[side]['open']['q'],30,every=0); stat('released')
qU,sd=K(place+[0,0,0.13]+d3,'open',sd)
o,ok=task.move_upper(S,o,qU,75,every=0); stat('up')
qR,sd=K(np.array([0.20,-0.25,1.20]),'open',sd)
o,ok=task.move_upper(S,o,qR,100,every=0); stat('retract-wp')
rest={'right_shoulder_pitch_joint':0.35,'right_shoulder_roll_joint':-0.18,'right_shoulder_yaw_joint':0.0,'right_elbow_joint':0.87,'right_wrist_roll_joint':0.0,'right_wrist_pitch_joint':0.0,'right_wrist_yaw_joint':0.0,'waist_yaw_joint':0.0,'waist_pitch_joint':0.0}
rest.update({k:0.0 for k in fj})
o,ok=task.move_upper(S,o,rest,100,every=0); stat('rest')
o,ok=task.move_upper(S,o,{},25,every=0)
cube,rgb=task.detect(o); robot.show(rgb,'after place')
print('cube now',cube)
if cube is not None: json.dump({'cube':list(cube['center']),'yaw':float(cube['yaw'])},open('cube.json','w'))
print('ok',ok,'t',o['time'])

