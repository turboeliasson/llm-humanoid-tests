import os, sys
sys.path.insert(0, os.getcwd())
c=open('ctl.py').read()
c=c.replace("        dx=np.linalg.solve(J.T@J+1e-8*np.eye(6), J.T@r)\n        x=x+dx",
            "        dx=np.linalg.solve(J.T@J+1e-5*np.eye(6), J.T@r)\n        mx=np.max(np.abs(dx))\n        if mx>0.2: dx*=0.2/mx\n        x=x+dx")
c=c.replace("    res(x)\n    return {j:q[j] for j in js}, np.linalg.norm(r)","    r=res(x)\n    return {j:q[j] for j in js}, np.linalg.norm(r)")
open('ctl.py','w').write(c)
w=open('walk.py').read()
w=w.replace("                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T, self.q, iters=10)\n                self.q.update(ql)",
            "                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T, self.q, iters=10)\n                if e<3e-3: self.q.update(ql)\n                else: self.bad=getattr(self,'bad',0)+1")
open('walk.py','w').write(w)
import walk, ctl, kin, numpy as np, json
from robot_sdk import robot
# offline check of leg reach for a 0.15 step with lowered pelvis
o=robot.observe()
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
for pz in [1.0085,0.97,0.95]:
    Pt=walk.Posture(qn,[0,-0.1,pz])
    f={'left_':np.array([0.0125,0.1044+0.15,0.0]),'right_':np.array([0.0118,-0.1038,0.0])}
    q=Pt.solve(f,np.array([0.012,-0.098]),pz,iters=6)
    _,e1=ctl.leg_ik('left_',(f['left_']-Pt.pel),np.eye(3),q,iters=40)
    print('pelz',pz,'pel',Pt.pel.round(3),'left knee',round(q['left_knee_joint'],3),'right knee',round(q['right_knee_joint'],3),'ik err',e1,'bad',getattr(Pt,'bad',0),'lar',round(q['left_ankle_roll_joint'],3),round(q['right_ankle_roll_joint'],3))
robot.reset()
o=robot.observe(); print('reset t', o['time'])
ctl.stiff()
robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
C0=ctl.Ctl()
o=ctl.run(C0,o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=walk.make_session(o,qn)
S.every=50
o,ok=S.run(o,100,lambda i:S._lastcom,tag='settle')
# lower pelvis gradually
for i in range(100):
    S.pelz=1.0085+(0.96-1.0085)*ctl.smooth((i+1)/100)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
print('lowered, roll',o['imu']['roll'],'pitch',o['imu']['pitch'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'])
S.every=25
seq=[('left_',0.15,'L1'),('right_',0.15,'R1'),('right_',-0.15,'R2'),('left_',-0.15,'L2')]
for sl,dy,tg in seq:
    o,ok=walk.step(S,o,sl,dy,tag=tg)
    print('==',tg,'ok',ok,'feet',{k:v.round(3) for k,v in S.feet.items()},'bad',getattr(S.P,'bad',0))
    if not ok: break
print('final odom',o['odometry'],'t',o['time'])
json.dump({k:list(map(float,v)) for k,v in S.feet.items()},open('feet_walk.json','w'))

