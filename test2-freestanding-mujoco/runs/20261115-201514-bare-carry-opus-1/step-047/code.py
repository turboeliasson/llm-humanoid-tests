import os, sys
sys.path.insert(0, os.getcwd())
code=r'''
import numpy as np, json, task, walk, ctl, kin, cam, manip, plan, seq
from robot_sdk import robot
def boot_and_transfer():
    H=manip.load_hands()
    ctl.set_yaw0(0.0)
    json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
    json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
    robot.reset()
    o=robot.observe()
    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
    qn=walk.nominal(o); qn['head_pitch_joint']=0.0
    o=ctl.run(ctl.Ctl(),o,75,lambda i:(qn,np.eye(3),'both'),every=0)
    S=task.load_session(o,pelz=1.0085); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}; S.copservo=None; S.C.ref=None; S.plan_upper=None
    for i in range(50):
        S.pelz=1.0085+(1.0-1.0085)*(i+1)/50
        o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
    o,ok=task.move_upper(S,o,{'head_pitch_joint':0.45},50,every=0)
    for pre in ['rh_','lh_']:
        fj=[j for j in robot.JOINTS if j.startswith(pre)]
        robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
    cube,rgb=task.detect(o); c=cube['center']
    o,ok,st=seq.pick(S,o,'right',c,[1,0,0],H)
    if not ok: return S,o,False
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
    if cube is None: return S,o,False
    c2=cube['center']; yaw=cube['yaw']
    o,ok,st=seq.pick(S,o,'left',c2,[np.cos(yaw),np.sin(yaw),0],H)
    if not ok: return S,o,False
    sd,delta2,K=st
    qC,sd,g,_,_=K(np.array([0.22,0.24,1.16])+delta2,'squeeze',sd)
    o,ok=task.move_upper(S,o,qC,120,every=0); o,ok=task.move_upper(S,o,{},25,every=0)
    return S,o,True
'''
open('boot.py','w').write(code)
import boot, task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
H=manip.load_hands()
S,o,ok=boot_and=boot.boot_and_transfer()
print('transfer ok',ok,'touch',o['touch']['left'],'t',o['time'])
if not ok: raise SystemExit
tc=json.load(open('throwcfg.json'))
def armcfg(phi): return {'left_shoulder_pitch_joint':tc['p'],'left_shoulder_roll_joint':phi,'left_shoulder_yaw_joint':0.0,'left_elbow_joint':tc['e'],'left_wrist_roll_joint':tc['wr'],'left_wrist_pitch_joint':0.0,'left_wrist_yaw_joint':0.0}
def pinch(T): return (kin.point(T,'left_thumb_tip')+kin.point(T,'left_index_tip'))/2
def check(o,tag,pexp=None):
    T,off=cam.world_T(o); p=pinch(T); t=o['touch']['left']
    good=(o['foot']['left']['force_N']>150 and o['foot']['right']['force_N']>150 and abs(o['imu']['roll'])<0.03 and t['thumb']>1.5 and t['ring']<1 and t['pinky']<1)
    if pexp is not None: good=good and np.linalg.norm(p-pexp)<0.06
    print(tag,'pinch',p.round(3),'exp',None if pexp is None else np.round(pexp,3),'touch',t,'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'roll',round(o['imu']['roll'],3),'GOOD',good)
    return good
def planned_pinch(S, up):
    q=dict(S.P.q); q.update(S.extra); q.update(up)
    P=walk.Posture(q,S.P.pel.copy()); P.solve(S.feet,S._lastcom,S.pelz,iters=4)
    return pinch(kin.fk(P.q,P.pel,np.eye(3)))
o,ok=walk.shift_to(S,o,walk.mid(S)+np.array([0,0.03]),n=75,tag='lean',rlim=0.06)
up1=armcfg(1.5); up1.update({'waist_roll_joint':-0.25,'waist_yaw_joint':0.0,'waist_pitch_joint':0.0,'head_yaw_joint':1.0,'head_pitch_joint':0.5})
pe1=planned_pinch(S,up1)
o,ok=task.move_upper(S,o,up1,150,every=0); o,ok=task.move_upper(S,o,{},25,every=0)
if not check(o,'side-high',pe1): raise SystemExit
up2=armcfg(0.6); pe2=planned_pinch(S,up2)
o,ok=task.move_upper(S,o,up2,100,every=0); o,ok=task.move_upper(S,o,{},40,every=0)
if not check(o,'pre-throw',pe2): raise SystemExit
def land(p,v,zl=0.86):
    a=4.905; disc=v[2]**2+4*a*(p[2]-zl)
    if disc<0: return (-9.0,0.0)
    t=(v[2]+np.sqrt(disc))/(2*a); return (p[1]+v[1]*t, p[0]+v[0]*t)
S.plan_upper=dict(S.extra)
robot.set_gains(kd={'left_shoulder_roll_joint':3,'left_shoulder_pitch_joint':10,'left_elbow_joint':10})
phi=0.6; om=0.0; released=None; logs=[]
movej=[j for j in robot.JOINTS if j.startswith('left_') and ('shoulder' in j or 'elbow' in j or 'wrist' in j)]+['waist_roll_joint','waist_pitch_joint','waist_yaw_joint']
for i in range(70):
    if phi<1.9: om=min(om+15*0.02,2.9)
    else: om=max(om-15*0.02,0.0)
    phi+=om*0.02
    S.extra['left_shoulder_roll_joint']=phi
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='',rlim=0.25)
    q=o['joint_pos']; T,off=cam.world_T(o); R=ctl.imu_R(o); p=pinch(T)
    qv=dict(q)
    for j in movej: qv[j]=q[j]+o['joint_vel'][j]*1e-3
    v=(pinch(kin.fk(qv,off,R))-p)/1e-3
    yl,xl=land(p,v); pa=q['left_shoulder_roll_joint']
    logs.append((round(o['time'],2),round(phi,2),round(pa,3),round(o['joint_vel']['left_shoulder_roll_joint'],2),p.round(3).tolist(),v.round(2).tolist(),round(yl,3),round(xl,3)))
    if released is None and pa>=1.25 and 1.18<=yl<=1.40 and -0.15<xl<0.15:
        S.extra.update(H['left']['open']['q']); released=logs[-1]
    if om==0.0 and phi>=1.95: break
for r in logs[::2]: print(r)
print('RELEASED',released)
o,ok=S.run(o,40,lambda k:S._lastcom,tag='',rlim=0.25)
S.plan_upper=None
robot.set_gains(kd={'left_shoulder_roll_joint':25,'left_shoulder_pitch_joint':25,'left_elbow_joint':25})
c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']; robot.show(rgb,'bin view')
T,off=cam.world_T(o); Rc,pc=cam.cam_pose(T)
r,g,b=[rgb[:,:,k].astype(int) for k in range(3)]; mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
if mask.sum()>20:
    vs,us=np.nonzero(mask); P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)])
    print('orange pts',len(P),'mean',P.mean(0).round(3),'min',P.min(0).round(3),'max',P.max(0).round(3))
else: print('no orange in view',mask.sum())
print('touch',o['touch']['left'],'roll',round(o['imu']['roll'],3),'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'t',o['time'])

