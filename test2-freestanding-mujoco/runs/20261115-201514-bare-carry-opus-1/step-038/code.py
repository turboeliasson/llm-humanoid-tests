import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
w=w.replace("            if any(k in j for k in ['hip_pitch','hip_roll','knee']): tau[j]=float(t[i])",
            "            if any(k in j for k in ['hip_pitch','hip_roll','knee','ankle_pitch','ankle_roll']): tau[j]=float(t[i])")
w=w.replace("            self.adj[0]=float(np.clip(self.adj[0]-0.01*self.C.e[0],-0.05,0.05))",
            "            if getattr(self,'copservo',None) is not None:\n                tgt_y,kk,side_ss=self.copservo\n                if side_ss is None:\n                    cw2,tot2=cop_world(o,feet)\n                    if cw2 is not None and tot2>300: self.adj[1]=float(np.clip(self.adj[1]+kk*(tgt_y-cw2[1]),-0.03,0.03))\n                else:\n                    fs=o['foot'][side_ss]\n                    if fs['force_N']>300 and fs['cop_xy_in_sole'] is not None:\n                        cy=feet[side_ss+'_'][1]+fs['cop_xy_in_sole'][1]\n                        self.adj[1]=float(np.clip(self.adj[1]+kk*(tgt_y-cy),-0.03,0.03))")
# replace trim loop with cop servo
a=w.index("    # trim: push COM toward stance until slider unloaded")
b=w.index("    Fs=o['foot'][slider[:-1]]['force_N']; cs=o['foot'][stance[:-1]]['cop_xy_in_sole']")
w=w[:a]+r'''    # CoP servo: put combined CoP at stance centre (+small medial)
    ctgt=st[1]+0.004*sgn
    S.copservo=(ctgt,0.01,None); cnt=0
    for k in range(120):
        if not ok: break
        o,ok=S.run(o,1,lambda i:S._lastcom,tag='')
        cw,_=cop_world(o,S.feet); Fs=o['foot'][slider[:-1]]['force_N']
        if cw is not None and Fs<25 and abs(cw[1]-ctgt)<0.007: cnt+=1
        else: cnt=0
        if cnt>=5: break
    extra=S.adj[1]
'''+w[b:]
w=w.replace("    sup=stance[:-1]\n    ctl.stiff(swing=slider)","    sup=stance[:-1]\n    S.copservo=(ctgt,0.003,stance[:-1])\n    ctl.stiff(swing=slider)")
w=w.replace("    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})\n    rel,yl,yr=rel_feet(o)",
            "    S.copservo=None\n    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})\n    rel,yl,yr=rel_feet(o)")
w=w.replace("print(tag,'pre-lift F_slider',Fs,'stance cop',cs,'trim',round(extra,4)","print(tag,'pre-lift F_slider',Fs,'stance cop',cs,'adj',np.round(S.adj,4)")
w=w.replace("    if Fs>45 or not ok or cs is None or abs(cs[1])>0.025:","    if Fs>45 or not ok or cs is None or abs(cs[1])>0.02:")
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
S=task.load_session(o,pelz=1.0085); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}; S.copservo=None
o,ok=task.move_upper(S,o,{k:v for k,v in carry.items() if not k.startswith('lh_')},100,every=0)
for i in range(75):
    S.pelz=1.0085+(0.95-1.0085)*ctl.smooth((i+1)/75)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
o,ok=S.run(o,75,lambda k:S._lastcom,tag='')
print('ready t',o['time'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'yaw',o['odometry']['yaw'],'pitch',round(o['imu']['pitch'],4),'e',S.C.e.round(3),'cops',o['foot']['left']['cop_xy_in_sole'],o['foot']['right']['cop_xy_in_sole'])
seq=[('left_',0.12,'L1'),('right_',0.12,'R1'),('right_',-0.12,'R2'),('left_',-0.12,'L2')]
for sl,dy,tg in seq:
    S.log=[]
    o,ok=walk.step(S,o,sl,dy,tag=tg)
    print('==',tg,'ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()},'pitch',round(o['imu']['pitch'],3),'yaw',round(o['odometry']['yaw'],3),'adj',np.round(S.adj,3))
    task.save_feet(S)
    if not ok:
        L=S.log
        for r in L[::4][-50:]: print(r)
        break
json.dump({'fyaw':S.fyaw,'adj':list(S.adj)},open('walkstate.json','w'))
print('odom',o['odometry'],'t',o['time'])

