import os, sys
sys.path.insert(0, os.getcwd())
import task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
o=robot.observe()
S=task.load_session(o,pelz=1.0); S.every=0
for i in range(60):
    S.pelz=1.0+(0.96-1.0)*ctl.smooth((i+1)/60)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
print('lowered t',o['time'],'touch',o['touch']['left'])
seq=[('left_',0.15,'L1'),('right_',0.15,'R1'),('left_',0.15,'L2'),('right_',0.15,'R2')]
for sl,dy in [(a,b) for a,b,_ in seq]:
    pass
allok=True
for sl,dy,tg in seq:
    o,ok=walk.step(S,o,sl,dy,tag=tg)
    print('==',tg,'ok',ok,'feet',{k:v.round(3) for k,v in S.feet.items()},'roll',round(o['imu']['roll'],3),'touch',{k:v for k,v in o['touch']['left'].items() if v>0},'t',o['time'])
    task.save_feet(S)
    if not ok: allok=False; break
print('allok',allok,'odom',o['odometry'],'t',o['time'])

