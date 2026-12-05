import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
w=w.replace("    S.fyaw={'left_':fy['left_'],'right_':fy['right_']}\n",
            "    S.fyaw={'left_':fy['left_'],'right_':fy['right_']}\n    zt=z\n    S.feet[slider]=S.feet[slider]+np.array([0,0,zt])\n    o,_=S.run(o,25,lambda i:S._lastcom,feet_fn=lambda i:{**S.feet, slider:S.feet[slider]-np.array([0,0,zt*ctl.smooth((i+1)/25)])},tag=tag+'-press',rlim=0.3)\n    S.feet[slider]=S.feet[slider]-np.array([0,0,zt])\n")
w=w.replace("    o,ok2=shift_to(S,o,mid(S),n=150,tag=tag+'-recenter',rlim=0.08)","    o,ok2=shift_to(S,o,mid(S),n=200,tag=tag+'-recenter',rlim=0.08)")
# detailed logging hook
w=w.replace("            if self.every and (i%self.every==0 or i==n-1):",
            "            if getattr(self,'log',None) is not None: self.log.append((round(o['time'],2),tag,o['foot']['left']['force_N'],o['foot']['right']['force_N'],o['foot']['left']['cop_xy_in_sole'],o['foot']['right']['cop_xy_in_sole'],round(o['imu']['roll'],3),round(o['imu']['pitch'],3),round(o['odometry']['yaw'],3),round(o['imu']['gyro'][2],3),np.round(self.C.e,3).tolist()))\n            if self.every and (i%self.every==0 or i==n-1):")
open('walk.py','w').write(w)
c=open('ctl.py').read()
if 'LIMCLAMP' not in c:
    c=c.replace("        self.e=e; self.da=da\n","        for k in list(cmd.keys()):\n            if k in LIMCLAMP: lo,hi=LIMCLAMP[k]; cmd[k]=min(max(cmd[k],lo+0.005),hi-0.005)\n        self.e=e; self.da=da\n")
    c=c.replace("class Ctl:","LIMCLAMP={j:robot.limits[j] for j in robot.JOINTS}\nclass Ctl:")
    open('ctl.py','w').write(c)
import walk, ctl, task, kin, numpy as np, json
from robot_sdk import robot
ctl.set_yaw0(0.0)
json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
o=robot.observe()
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
carry=json.load(open('carry.json'))['carry_upper']
for pz,st in [(0.95,0.12),(0.96,0.12),(0.95,0.13)]:
    Pt=walk.Posture(qn,[0,-0.1,pz]); Pt.q.update(carry)
    f={'left_':np.array([0.0125,0.1044+st,0.0]),'right_':np.array([0.0118,-0.1038,0.0])}
    q=Pt.solve(f,np.array([0.012,-0.104]),pz,iters=6)
    print('pz',pz,'step',st,'knees',round(q['left_knee_joint'],2),round(q['right_knee_joint'],2),'ankle rolls',round(q['left_ankle_roll_joint'],3),round(q['right_ankle_roll_joint'],3),'bad',getattr(Pt,'bad',0))
robot.reset()
o=robot.observe(); print('reset t',o['time'])
ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
o=ctl.run(ctl.Ctl(),o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=task.load_session(o,pelz=1.0085); S.every=0
o,ok=task.move_upper(S,o,{k:v for k,v in carry.items() if not k.startswith('lh_')},100,every=0)
for i in range(75):
    S.pelz=1.0085+(0.95-1.0085)*ctl.smooth((i+1)/75)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
print('ready t',o['time'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'yaw',o['odometry']['yaw'])
S.log=[]
o,ok=walk.step(S,o,'left_',0.12,tag='L1')
print('== L1 ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()})
L=S.log
idx=[i for i,r in enumerate(L) if r[1] in ('L1-lower','','L1-settle','L1-press','L1-recenter')]
start=max(0,idx[0]-5) if idx else 0
for r in L[start::3][:120]: print(r)
json.dump([list(map(str,r)) for r in L],open('log_L1.json','w'))
if ok:
    S.log=None
    o,ok=walk.step(S,o,'right_',0.12,tag='R1')
    print('== R1 ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()})
task.save_feet(S)
print('odom',o['odometry'],'t',o['time'])

