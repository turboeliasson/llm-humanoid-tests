import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
# 1) x-bias integrator + yaw-consistent planning in Shuffler.run
w=w.replace("            qp = self.P.solve(feet, com+self.adj, self.pelz, fyaw=getattr(self,'fyaw',None))\n            qp.update(self.extra)\n            cmd=self.C.tick(o,qp,np.eye(3),sup)",
            "            fy=getattr(self,'fyaw',None) or {'left_':0.0,'right_':0.0}\n            Rp=kin.axang([0,0,1],0.5*(fy['left_']+fy['right_']))\n            qp = self.P.solve(feet, com+self.adj, self.pelz, R=Rp, fyaw=fy)\n            qp.update(self.extra)\n            cmd=self.C.tick(o,qp,Rp,sup)\n            self.adj[0]=float(np.clip(self.adj[0]-0.01*self.C.e[0],-0.05,0.05))")
# Posture.solve: feet yaw relative to pelvis R
w=w.replace("                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T@Rf, self.q, iters=10)",
            "                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T@Rf, self.q, iters=10)")
# 2) touchdown handling: blend to measured position, slight press
old_start=w.index("    rel,yl,yr=rel_feet(o)\n    fy,_=foot_yaws(o)")
old_end=w.index("    o,ok2=S.run(o,10,lambda i:S._lastcom,tag=tag+'-settle',rlim=0.3)")
w=w[:old_start]+r'''    rel,yl,yr=rel_feet(o)
    fy,_=foot_yaws(o)
    planned=np.array([p[0],p[1],0.0])
    if slider=='left_': meas=S.feet['right_']+np.array([rel[0],rel[1],0.0])
    else: meas=S.feet['left_']-np.array([rel[0],rel[1],0.0])
    if verbose: print(tag,'touchdown z',round(z,4),'F',o['foot'][slider[:-1]]['force_N'],'ok',okall,'planned',planned[:2].round(3),'meas',meas[:2].round(3),'fyaw',{k:round(v,3) for k,v in fy.items()},'yawodom',round(o['odometry']['yaw'],3),'adj',np.round(S.adj,3))
    fy0=dict(S.fyaw)
    def pf(i,n=25):
        s=ctl.smooth((i+1)/n)
        S.fyaw={k:fy0[k]+(fy[k]-fy0[k])*s for k in fy}
        f=dict(S.feet); f[slider]=planned+(meas-planned)*s+np.array([0,0,-0.002*s]); return f
    o,_=S.run(o,25,lambda i:S._lastcom,feet_fn=pf,tag=tag+'-press',rlim=0.3)
    S.feet[slider]=meas+np.array([0,0,-0.002])
'''+w[old_end:]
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
S=task.load_session(o,pelz=1.0085); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}
o,ok=task.move_upper(S,o,{k:v for k,v in carry.items() if not k.startswith('lh_')},100,every=0)
for i in range(75):
    S.pelz=1.0085+(0.95-1.0085)*ctl.smooth((i+1)/75)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
o,ok=S.run(o,75,lambda k:S._lastcom,tag='')
print('ready t',o['time'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'yaw',o['odometry']['yaw'],'pitch',o['imu']['pitch'],'adj',S.adj.round(3),'e',S.C.e.round(3))
S.log=[]
seq=[('left_',0.12,'L1'),('right_',0.12,'R1'),('right_',-0.12,'R2'),('left_',-0.12,'L2')]
for sl,dy,tg in seq:
    S.log=[]
    o,ok=walk.step(S,o,sl,dy,tag=tg)
    print('==',tg,'ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()},'fyaw',{k:round(v,3) for k,v in S.fyaw.items()},'pitch',round(o['imu']['pitch'],3),'yaw',round(o['odometry']['yaw'],3))
    task.save_feet(S)
    if not ok:
        L=S.log; idx=[i for i,r in enumerate(L) if r[1].endswith(('press','settle','recenter'))]
        for r in L[max(0,(idx[0] if idx else len(L))-10)::3][:60]: print(r)
        break
json.dump({'fyaw':S.fyaw,'adj':list(S.adj)},open('walkstate.json','w'))
print('odom',o['odometry'],'t',o['time'])

