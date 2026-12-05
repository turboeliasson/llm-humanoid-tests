import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
a=w.index("    seqs=[('lift',40,")
b=w.index("    S.copservo=None\n    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})\n    rel,yl,yr=rel_feet(o)")
w=w[:a]+r'''    seqs=[('lift',40,lambda i,n: f0+np.array([0,0,h*ctl.smooth((i+1)/n)])),
          ('move',75,lambda i,n: f0+np.array([0,dy*ctl.smooth((i+1)/n),h])),
          ('lower',30,lambda i,n: f0+np.array([0,dy,h-(h-0.015)*ctl.smooth((i+1)/n)]))]
    okall=True
    for name,n,fn in seqs:
        if name=='move':
            def yfn(i,n=n): S.fyaw[slider]=yaw0+(yaw_land-yaw0)*ctl.smooth((i+1)/n); return com
        else:
            yfn=lambda i: com
        o,ok=S.run(o,n,yfn, feet_fn=mk(lambda i,fn=fn,n=n: fn(i,n)), sup=sup, tag=tag+'-'+name, rlim=0.06)
        if not ok: okall=False; break
    p=cur['p'].copy(); z=p[2]
    for k in range(70):
        z=z-0.0005 if okall else z-0.003
        o,ok=S.run(o,1,lambda i: com, feet_fn=mk(lambda i: np.array([p[0],p[1],z])), sup=sup, tag=tag+'-touch', rlim=0.5)
        if o['foot'][slider[:-1]]['force_N']>30: break
'''+w[b:]
open('walk.py','w').write(w)
import walk, ctl, task, kin, numpy as np, json
from robot_sdk import robot
ctl.set_yaw0(0.0)
json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
o=robot.observe()
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
carry=json.load(open('carry.json'))['carry_upper']
robot.reset()
o=robot.observe(); print('reset t',o['time'])
ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
o=ctl.run(ctl.Ctl(),o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=task.load_session(o,pelz=1.0085); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}; S.copservo=None; S.C.ref=None
o,ok=task.move_upper(S,o,{k:v for k,v in carry.items() if not k.startswith('lh_')},100,every=0)
for i in range(75):
    S.pelz=1.0085+(0.95-1.0085)*ctl.smooth((i+1)/75)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
o,ok=S.run(o,50,lambda k:S._lastcom,tag='')
print('ready t',o['time'],'pitch',round(o['imu']['pitch'],4),'e',S.C.e.round(3))
seq=[('left_',0.12,'L1'),('right_',0.12,'R1'),('right_',-0.12,'R2'),('left_',-0.12,'L2')]
for sl,dy,tg in seq:
    S.log=[]
    o,ok=walk.step(S,o,sl,dy,tag=tg)
    print('==',tg,'ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()},'pitch',round(o['imu']['pitch'],3),'yaw',round(o['odometry']['yaw'],3),'adj',np.round(S.adj,3))
    task.save_feet(S)
    if not ok:
        L=S.log; idx=[i for i,r in enumerate(L) if r[1].endswith('touch')]
        for r in L[(idx[0]-4 if idx else 0)::2][:40]: print(r)
        break
json.dump({'fyaw':S.fyaw,'adj':list(S.adj)},open('walkstate.json','w'))
print('odom',o['odometry'],'t',o['time'])

