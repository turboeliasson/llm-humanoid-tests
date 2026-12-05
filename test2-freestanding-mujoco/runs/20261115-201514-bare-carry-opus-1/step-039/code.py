import os, sys
sys.path.insert(0, os.getcwd())
c=open('ctl.py').read()
if 'self.ref' not in c:
    c=c.replace("        da=ca-support_pt(sla,sra,sup); dp=cp-support_pt(slp,srp,sup)\n        e=(da-dp)[:2]\n        if self.prev is None: self.prev=e",
                "        ref=getattr(self,'ref',None) or sup\n        if ref!=getattr(self,'_lastref',ref): self.prev=None\n        self._lastref=ref\n        da=ca-support_pt(sla,sra,ref); dp=cp-support_pt(slp,srp,ref)\n        e=(da-dp)[:2]\n        if self.prev is None: self.prev=e")
    c=c.replace("        self.v=0.6*self.v+0.4*vr","        vr=np.clip(vr,-0.3,0.3)\n        self.v=0.6*self.v+0.4*vr")
    open('ctl.py','w').write(c)
w=open('walk.py').read()
w=w.replace("    sup=stance[:-1]\n    S.copservo=(ctgt,0.003,stance[:-1])","    sup=stance[:-1]\n    S.C.ref=stance[:-1]\n    S.copservo=(ctgt,0.003,stance[:-1])")
w=w.replace("    planned=np.array([p[0],p[1],0.0])","    planned=np.array([p[0],p[1],z])")
w=w.replace("        f=dict(S.feet); f[slider]=planned+(meas-planned)*s+np.array([0,0,-0.002*s]); return f",
            "        f=dict(S.feet); m2=meas.copy(); m2[2]=-0.002; f[slider]=planned+(m2-planned)*s; return f")
w=w.replace("    S.feet[slider]=meas+np.array([0,0,-0.002])\n","    S.feet[slider]=meas+np.array([0,0,-0.002])\n    o,_=S.run(o,10,lambda i:S._lastcom,tag=tag+'-hold2',rlim=0.3)\n    S.C.ref=None\n")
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
        L=S.log; idx=[i for i,r in enumerate(L) if r[1].endswith('lower')]
        for r in L[(idx[-1]-6 if idx else 0)::2][:45]: print(r)
        break
json.dump({'fyaw':S.fyaw,'adj':list(S.adj)},open('walkstate.json','w'))
print('odom',o['odometry'],'t',o['time'])

