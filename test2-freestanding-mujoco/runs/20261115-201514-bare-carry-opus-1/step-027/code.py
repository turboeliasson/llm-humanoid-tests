import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
w=w.replace("    def run(self, o, n, com_fn, feet_fn=None, sup='both', tag='', ki=0.015):","    def run(self, o, n, com_fn, feet_fn=None, sup='both', tag='', ki=0.015, rlim=0.05):")
w=w.replace("            if abs(o['imu']['roll'])>0.05 or abs(o['imu']['pitch'])>0.15:","            if abs(o['imu']['roll'])>rlim or abs(o['imu']['pitch'])>0.15:")
i0=w.index("def step(")
w=w[:i0]+r'''def step(S, o, slider, dy, h=0.04, tag='step', med=0.006):
    stance='right_' if slider=='left_' else 'left_'
    sgn = 1.0 if slider=='left_' else -1.0
    st=S.feet[stance][:2]
    tgt=st+np.array([0,med*sgn])
    m=mid(S)
    o,ok=shift_to(S,o,m+(tgt-m)*0.7,n=100,tag=tag+'-shiftA')
    if ok: o,ok=shift_to(S,o,tgt,n=100,tag=tag+'-shiftB')
    if ok: o,ok=S.run(o,25,lambda i:S._lastcom,tag=tag+'-hold')
    Fs=o['foot'][slider[:-1]]['force_N']
    print(tag,'pre-lift F_slider',Fs,'stance cop',o['foot'][stance[:-1]]['cop_xy_in_sole'],'ok',ok)
    if Fs>80 or not ok:
        print('not ready; recentre'); o,_=shift_to(S,o,m,n=60,tag=tag+'-back'); return o,False
    sup=stance[:-1]
    ctl.stiff(swing=slider)
    robot.set_gains(kp={stance+'ankle_roll_joint':600}, kd={stance+'ankle_roll_joint':8})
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
        o,ok=S.run(o,n,lambda i: com, feet_fn=mk(lambda i,fn=fn,n=n: fn(i,n)), sup=sup, tag=tag+'-'+name, rlim=0.06)
        if not ok: okall=False; break
    p=cur['p'].copy()
    for k in range(40):
        z=min(p[2],0.004)-0.0005*(k+1) if okall else p[2]-0.004*(k+1)
        o,ok=S.run(o,1,lambda i: com, feet_fn=mk(lambda i: np.array([p[0],p[1],z])), sup=sup, tag='', rlim=0.5)
        if o['foot'][slider[:-1]]['force_N']>60: break
    print(tag,'touchdown z',round(z,4),'F',o['foot'][slider[:-1]]['force_N'],'ok',okall)
    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
    rel,yl,yr=rel_feet(o)
    if slider=='left_': S.feet['left_']=S.feet['right_']+np.array([rel[0],rel[1],0.0])
    else: S.feet['right_']=S.feet['left_']-np.array([rel[0],rel[1],0.0])
    print(tag,'measured rel',rel.round(4),'yaws',round(yl,3),round(yr,3))
    o,ok2=S.run(o,10,lambda i:S._lastcom,tag=tag+'-settle',rlim=0.3)
    o,ok2=shift_to(S,o,mid(S),n=150,tag=tag+'-recenter')
    return o, okall and ok2
'''
open('walk.py','w').write(w)
def patch_shift():
    w=open('walk.py').read()
    w=w.replace("def shift_to(S, o, target, n=150, tag='shift'):\n    start=np.asarray(S._lastcom); target=np.asarray(target,float); S._lastcom=target\n    return S.run(o,n,lambda i: start+(target-start)*ctl.smooth((i+1)/n),tag=tag)",
                "def shift_to(S, o, target, n=150, tag='shift', rlim=0.05):\n    start=np.asarray(S._lastcom); target=np.asarray(target,float); S._lastcom=target\n    return S.run(o,n,lambda i: start+(target-start)*ctl.smooth((i+1)/n),tag=tag,rlim=rlim)")
    open('walk.py','w').write(w)
patch_shift()
import walk, ctl, kin, numpy as np, json
from robot_sdk import robot
robot.reset()
o=robot.observe(); print('reset t', o['time'])
ctl.stiff()
robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
C0=ctl.Ctl()
o=ctl.run(C0,o,75,lambda i:(qn,np.eye(3),'both'),every=0)
S=walk.make_session(o,qn)
o,ok=S.run(o,50,lambda i:S._lastcom,tag='settle')
o,ok=walk.step(S,o,'left_',0.12,tag='L1')
if ok:
    o,ok=walk.step(S,o,'right_',0.12,tag='R1')
print('ok',ok,'feet',{k:v.round(3) for k,v in S.feet.items()},'odom',o['odometry'],'t',o['time'])
json.dump({k:list(map(float,v)) for k,v in S.feet.items()},open('feet_walk.json','w'))

