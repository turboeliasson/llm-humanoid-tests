import os, sys
sys.path.insert(0, os.getcwd())
s=open('ctl.py').read()
if 'Ky' not in s:
    s=s.replace("def __init__(self, Kp=2.0, Kd=0.5, Kr=1.0, Krd=0.2):\n        self.Kp,self.Kd,self.Kr,self.Krd=Kp,Kd,Kr,Krd",
                "def __init__(self, Kp=2.0, Kd=0.5, Kr=1.0, Krd=0.2, Ky=0.5, Kdy=0.1):\n        self.Kp,self.Kd,self.Kr,self.Krd=Kp,Kd,Kr,Krd\n        self.Ky,self.Kdy=Ky,Kdy")
    s=s.replace("        self.e=e; self.da=da\n",
                "        if not (sup in ('left','right')):\n            dy=-(self.Ky*e[1]+self.Kdy*self.v[1]); dy=max(-0.03,min(0.03,dy))\n            for s2 in ['left_','right_']:\n                cmd[s2+'hip_roll_joint']=cmd[s2+'hip_roll_joint']-dy/0.9\n                cmd[s2+'ankle_roll_joint']=cmd[s2+'ankle_roll_joint']+dy/0.9\n        self.e=e; self.da=da\n")
    s=s.replace("            kp[s+j]=1000; kd[s+j]=25\n","            kp[s+j]=1000; kd[s+j]=(80 if 'roll' in j else 40)\n")
    open('ctl.py','w').write(s)
s=open('walk.py').read()
s=s.replace("            if cw is not None and tot>300:\n                self.adj[1]=np.clip(self.adj[1]+ki*(com[1]-cw[1]),-0.03,0.03)\n","")
s=s.replace("            if abs(o['imu']['roll'])>0.12 or abs(o['imu']['pitch'])>0.2:","            if abs(o['imu']['roll'])>0.05 or abs(o['imu']['pitch'])>0.15:")
open('walk.py','w').write(s)
import walk, ctl, kin, numpy as np, json
from robot_sdk import robot
robot.reset()
o=robot.observe(); print('reset t', o['time'])
ctl.stiff()
robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
C=ctl.Ctl()
o=ctl.run(C,o,100,lambda i:(qn,np.eye(3),'both'),every=20,tag='land')
P=walk.Posture(qn,[0,0,1.0085])
feet={k:v.copy() for k,v in walk.FEET0.items()}
S=walk.Shuffler(C,P,feet,pelz=1.0085,every=20)
mid=lambda f:(f['left_'][:2]+f['right_'][:2])/2
m0=mid(feet); S._lastcom=m0
o,ok=S.run(o,50,lambda i:m0,tag='settle')
def shift_to(o, frac_left, n=150, tag='shift'):
    start=np.asarray(S._lastcom)
    target=frac_left*S.feet['left_'][:2]+(1-frac_left)*S.feet['right_'][:2]
    S._lastcom=target
    return S.run(o,n,lambda i: start+(target-start)*ctl.smooth((i+1)/n),tag=tag)
o,ok=shift_to(o,0.2,tag='toR')
if ok: o,ok=S.run(o,50,lambda i:S._lastcom,tag='holdR')
if not ok:
    o,_=S.run(o,100,lambda i:m0,tag='recover')
print('ok',ok,'t',o['time'],'odom',o['odometry'])

