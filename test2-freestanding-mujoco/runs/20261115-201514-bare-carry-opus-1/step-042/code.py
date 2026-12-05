import os, sys
sys.path.insert(0, os.getcwd())
import task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
o=robot.observe()
H=manip.load_hands()
carry=json.load(open('carry.json'))['carry_upper']
S=task.load_session(o,pelz=1.0); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}; S.copservo=None; S.C.ref=None
S.extra.update(carry); S.P.q.update(carry)
o,ok=S.run(o,10,lambda k:S._lastcom,tag='')
for i in range(60):
    S.pelz=1.0+(0.95-1.0)*ctl.smooth((i+1)/60)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
o,ok=S.run(o,25,lambda k:S._lastcom,tag='')
print('ready t',o['time'],'touch',o['touch']['left'],'pitch',round(o['imu']['pitch'],4))
seqs=[('left_',0.138,'L1'),('right_',0.102,'R1'),('left_',0.138,'L2'),('right_',0.102,'R2'),('left_',0.138,'L3'),('right_',0.102,'R3'),('left_',0.138,'L4')]
allok=True
for sl,dy,tg in seqs:
    o,ok=walk.step(S,o,sl,dy,tag=tg,verbose=False)
    if not ok and abs(o['imu']['roll'])<0.04 and abs(o['imu']['pitch'])<0.05:
        print(tg,'retry'); o,ok=walk.step(S,o,sl,dy,tag=tg+'r',verbose=False)
    print('==',tg,'ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()},'yaw',round(o['odometry']['yaw'],3),'odom',round(o['odometry']['x'],3),round(o['odometry']['y'],3),'touch',round(o['touch']['left']['thumb'],1),'t',round(o['time'],1))
    task.save_feet(S); json.dump({'fyaw':S.fyaw,'adj':list(S.adj),'pelz':S.pelz},open('walkstate.json','w'))
    if not ok: allok=False; break
if not allok: raise SystemExit
fl,fr=S.feet['left_'],S.feet['right_']
comT=0.75*fl[:2]+0.25*fr[:2]
o,ok=walk.shift_to(S,o,comT,n=100,tag='toL',rlim=0.06)
T,off=cam.world_T(o); corr=np.array([o['odometry']['x'],o['odometry']['y']])-off[:2]
print('frame corr (odom - myframe)',corr.round(3),'pelvis myframe',off.round(3))
tgt=np.array([0.0,1.30,1.10])-np.r_[corr,0.0]
q0=dict(S.P.q); q0.update(S.extra)
tasks=[('pos','left_thumb_tip',tgt+np.array([0,-0.02,0]),1.0),('pos','left_index_tip',tgt+np.array([0,0.02,0]),1.0),('jnt','waist_roll_joint',0.0,0.01),('jnt','waist_pitch_joint',0.0,0.02),('jnt','waist_yaw_joint',0.0,0.02)]
free=plan.armj('left_')+['waist_yaw_joint','waist_pitch_joint','waist_roll_joint']
fy=S.fyaw; Rp=kin.axang([0,0,1],0.5*(fy['left_']+fy['right_']))
feetwb={s:(np.asarray(S.feet[s],float),kin.axang([0,0,1],fy[s])) for s in ['left_','right_']}
q,pel,err=plan.wb(q0,feetwb,S.pelz,Rp,comT,tasks,free,iters=3)
Tq=kin.fk(q,pel,Rp); pin=(kin.point(Tq,'left_thumb_tip')+kin.point(Tq,'left_index_tip'))/2
print('drop plan pinch',pin.round(3),'target',tgt.round(3),{k:round(q[k],2) for k in free})
if pin[1]+corr[1]<1.16: print('cannot reach bin'); raise SystemExit
up={k:q[k] for k in free}
o,ok=task.move_upper(S,o,up,175,every=0); o,ok=task.move_upper(S,o,{},25,every=0)
T,off=cam.world_T(o); pa=(kin.point(T,'left_thumb_tip')+kin.point(T,'left_index_tip'))/2
pw=pa+np.r_[corr,0.0]
print('actual pinch world',pw.round(3),'touch',o['touch']['left'],'ok',ok,'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'])
if not (1.15<pw[1]<1.45 and -0.15<pw[0]<0.15 and pw[2]>0.97): print('not over bin'); raise SystemExit
op={k:v for k,v in H['left']['open']['q'].items()}
o,ok=task.move_upper(S,o,op,20,every=0); o,ok=task.move_upper(S,o,{},40,every=0)
print('after open touch',o['touch']['left'])
o,ok=task.move_upper(S,o,{'head_yaw_joint':1.1,'head_pitch_joint':0.55},50,every=0)
c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']; robot.show(rgb,'bin after drop')
T,off=cam.world_T(o); Rc,pc=cam.cam_pose(T)
r,g,b=[rgb[:,:,i].astype(int) for i in range(3)]; mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
if mask.sum()>20:
    vs,us=np.nonzero(mask); P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)])+np.r_[corr,0.0]
    print('orange world mean',P.mean(0).round(3),'min',P.min(0).round(3),'max',P.max(0).round(3),'n',len(P))
else: print('no orange seen', mask.sum())
json.dump({k:list(map(float,v)) for k,v in S.feet.items()},open('feet_walk.json','w'))
json.dump({'upper':S.extra,'comT':list(comT),'corr':list(corr)},open('final.json','w'))
print('t',o['time'],'odom',o['odometry'])

