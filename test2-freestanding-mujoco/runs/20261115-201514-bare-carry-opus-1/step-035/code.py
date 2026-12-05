import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
# feet yaw support in Posture
w=w.replace("    def solve(self, feet, com_xy, pelz, R=np.eye(3), iters=3):",
            "    def solve(self, feet, com_xy, pelz, R=np.eye(3), iters=3, fyaw=None):")
w=w.replace("                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T, self.q, iters=10)",
            "                Rf=kin.axang([0,0,1],(fyaw or {}).get(s,0.0)) if fyaw else np.eye(3)\n                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T@Rf, self.q, iters=10)")
w=w.replace("            qp = self.P.solve(feet, com+self.adj, self.pelz)","            qp = self.P.solve(feet, com+self.adj, self.pelz, fyaw=getattr(self,'fyaw',None))")
i0=w.index("def step(")
w=w[:i0]+r'''def foot_yaws(o):
    q=o['joint_pos']; R=ctl.imu_R(o); T=kin.fk(q,(0,0,0),R)
    out={}
    for s in ['left_','right_']:
        Rf=kin.point_R(T,s+'sole'); out[s]=float(np.arctan2(Rf[1,0],Rf[0,0]))
    return out, T
def step(S, o, slider, dy, h=0.04, tag='step', med=0.006, verbose=True):
    stance='right_' if slider=='left_' else 'left_'
    sgn = 1.0 if slider=='left_' else -1.0
    st=S.feet[stance][:2]
    tgt=st+np.array([0,med*sgn])
    m=mid(S)
    o,ok=shift_to(S,o,m+(tgt-m)*0.7,n=100,tag=tag+'-shiftA')
    if ok: o,ok=shift_to(S,o,tgt,n=100,tag=tag+'-shiftB')
    if ok: o,ok=S.run(o,20,lambda i:S._lastcom,tag=tag+'-hold')
    # trim: push COM toward stance until slider unloaded
    extra=0.0; cnt=0
    for k in range(100):
        if not ok: break
        Fs=o['foot'][slider[:-1]]['force_N']
        if Fs<25: cnt+=1
        else: cnt=0
        if cnt>=5: break
        if Fs>=25 and extra<0.022:
            extra+=0.0005; S._lastcom=S._lastcom-np.array([0,0.0005*sgn])
        o,ok=S.run(o,1,lambda i:S._lastcom,tag='')
    Fs=o['foot'][slider[:-1]]['force_N']; cs=o['foot'][stance[:-1]]['cop_xy_in_sole']
    if verbose: print(tag,'pre-lift F_slider',Fs,'stance cop',cs,'trim',round(extra,4),'ok',ok,'yawodom',round(o['odometry']['yaw'],3))
    if Fs>45 or not ok or cs is None or abs(cs[1])>0.025:
        print(tag,'not ready; recentre'); o,_=shift_to(S,o,m,n=80,tag=tag+'-back',rlim=0.2); return o,False
    sup=stance[:-1]
    ctl.stiff(swing=slider)
    robot.set_gains(kp={stance+'ankle_roll_joint':600}, kd={stance+'ankle_roll_joint':8})
    if not hasattr(S,'fyaw') or S.fyaw is None: S.fyaw={'left_':0.0,'right_':0.0}
    yaw_land=S.fyaw[stance]; yaw0=S.fyaw[slider]
    f0=S.feet[slider].copy(); com=S._lastcom.copy()
    cur={'p':f0.copy()}
    def mk(fn):
        def ff(i):
            f=dict(S.feet); p=fn(i); cur['p']=p; f[slider]=p; return f
        return ff
    seqs=[('lift',40,lambda i,n: f0+np.array([0,0,h*ctl.smooth((i+1)/n)])),
          ('move',75,lambda i,n: f0+np.array([0,dy*ctl.smooth((i+1)/n),h])),
          ('lower',40,lambda i,n: f0+np.array([0,dy,h-(h-0.004)*ctl.smooth((i+1)/n)]))]
    okall=True
    for name,n,fn in seqs:
        if name=='move':
            def yfn(i,n=n): S.fyaw[slider]=yaw0+(yaw_land-yaw0)*ctl.smooth((i+1)/n); return com
        else:
            yfn=lambda i: com
        o,ok=S.run(o,n,yfn, feet_fn=mk(lambda i,fn=fn,n=n: fn(i,n)), sup=sup, tag=tag+'-'+name, rlim=0.06)
        if not ok: okall=False; break
    p=cur['p'].copy()
    for k in range(40):
        z=min(p[2],0.004)-0.0005*(k+1) if okall else p[2]-0.004*(k+1)
        o,ok=S.run(o,1,lambda i: com, feet_fn=mk(lambda i: np.array([p[0],p[1],z])), sup=sup, tag='', rlim=0.5)
        if o['foot'][slider[:-1]]['force_N']>60: break
    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
    rel,yl,yr=rel_feet(o)
    fy,_=foot_yaws(o)
    if slider=='left_': S.feet['left_']=S.feet['right_']+np.array([rel[0],rel[1],0.0])
    else: S.feet['right_']=S.feet['left_']-np.array([rel[0],rel[1],0.0])
    S.fyaw={'left_':fy['left_'],'right_':fy['right_']}
    if verbose: print(tag,'touchdown z',round(z,4),'F',o['foot'][slider[:-1]]['force_N'],'ok',okall,'rel',rel.round(3),'fyaw',{k:round(v,3) for k,v in fy.items()},'yawodom',round(o['odometry']['yaw'],3))
    o,ok2=S.run(o,10,lambda i:S._lastcom,tag=tag+'-settle',rlim=0.3)
    o,ok2=shift_to(S,o,mid(S),n=150,tag=tag+'-recenter',rlim=0.08)
    return o, okall and ok2
'''
open('walk.py','w').write(w)
import walk, ctl, task, kin, plan, numpy as np, json
from robot_sdk import robot
ctl.set_yaw0(0.0)
json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
o=robot.observe()
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
carry=json.load(open('carry.json'))['carry_upper']
for pz in [0.93,0.92]:
    Pt=walk.Posture(qn,[0,-0.1,pz]); Pt.q.update(carry)
    f={'left_':np.array([0.0125,0.1044+0.2,0.0]),'right_':np.array([0.0118,-0.1038,0.0])}
    q=Pt.solve(f,np.array([0.012,-0.098]),pz,iters=6)
    _,e1=ctl.leg_ik('left_',(f['left_']-Pt.pel),np.eye(3),q,iters=40)
    print('pz',pz,'pel',Pt.pel.round(3),'knees',round(q['left_knee_joint'],2),round(q['right_knee_joint'],2),'ikerr',e1,'bad',getattr(Pt,'bad',0),'ankle rolls',round(q['left_ankle_roll_joint'],2),round(q['right_ankle_roll_joint'],2))
robot.reset()
o=robot.observe(); print('reset t',o['time'])
ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
o=ctl.run(ctl.Ctl(),o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=task.load_session(o,pelz=1.0085); S.every=0
o,ok=task.move_upper(S,o,{k:v for k,v in carry.items() if not k.startswith('lh_')},100,every=0)
for i in range(75):
    S.pelz=1.0085+(0.93-1.0085)*ctl.smooth((i+1)/75)
    o,ok=S.run(o,1,lambda k:S._lastcom,tag='')
print('ready t',o['time'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'])
seq=[('left_',0.2,'L1'),('right_',0.2,'R1'),('left_',0.2,'L2'),('right_',0.2,'R2'),('left_',0.15,'L3'),
     ('left_',-0.15,'L3b'),('right_',-0.2,'R2b'),('left_',-0.2,'L2b'),('right_',-0.2,'R1b'),('left_',-0.2,'L1b')]
for sl,dy,tg in seq:
    o,ok=walk.step(S,o,sl,dy,tag=tg)
    print('==',tg,'ok',ok,'feet',{k:v[:2].round(3) for k,v in S.feet.items()},'t',round(o['time'],1))
    task.save_feet(S)
    if not ok: break
print('odom',o['odometry'],'t',o['time'])

