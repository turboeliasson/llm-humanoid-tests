import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
def make_session(o, qn, pelz=1.0085):
    C=ctl.Ctl()
    P=Posture(qn,[0,0,pelz])
    feet={k:v.copy() for k,v in FEET0.items()}
    S=Shuffler(C,P,feet,pelz=pelz,every=25)
    S._lastcom=(feet['left_'][:2]+feet['right_'][:2])/2
    return S
def mid(S): return (S.feet['left_'][:2]+S.feet['right_'][:2])/2
def shift_to(S, o, target, n=150, tag='shift'):
    start=np.asarray(S._lastcom); target=np.asarray(target,float); S._lastcom=target
    return S.run(o,n,lambda i: start+(target-start)*ctl.smooth((i+1)/n),tag=tag)
def step(S, o, slider, dy, h=0.04, tag='step'):
    stance='right_' if slider=='left_' else 'left_'
    sgn = 1.0 if slider=='left_' else -1.0     # medial direction for stance foot
    st=S.feet[stance][:2]
    o,ok=shift_to(S,o,st+np.array([0,0.006*sgn]),n=150,tag=tag+'-shift')
    if not ok: return o,False
    o,ok=S.run(o,25,lambda i:S._lastcom,tag=tag+'-hold')
    Fs=o['foot'][slider[:-1]]['force_N']
    print(tag,'pre-lift F_slider',Fs,'stance cop',o['foot'][stance[:-1]]['cop_xy_in_sole'])
    if Fs>80 or not ok:
        print('not unloaded; abort'); return o,False
    sup=stance[:-1]
    S.C.Kp,S.C.Kd,S.C.Kr,S.C.Krd=3.0,0.6,6.0,1.5
    ctl.stiff(swing=slider)
    robot.set_gains(kp={stance+'ankle_roll_joint':600}, kd={stance+'ankle_roll_joint':8})
    f0=S.feet[slider].copy(); com=S._lastcom.copy()
    def mk(fn):
        def ff(i):
            f=dict(S.feet); f[slider]=fn(i); return f
        return ff
    def guard(o,ok,phase):
        if ok: return True
        print('ABORT in',phase); return False
    seqs=[('lift',40,lambda i,n: f0+np.array([0,0,h*ctl.smooth((i+1)/n)])),
          ('move',75,lambda i,n: f0+np.array([0,dy*ctl.smooth((i+1)/n),h])),
          ('lower',40,lambda i,n: f0+np.array([0,dy,h-(h-0.004)*ctl.smooth((i+1)/n)]))]
    okall=True
    for name,n,fn in seqs:
        o,ok=S.run(o,n,lambda i: com, feet_fn=mk(lambda i,fn=fn,n=n: fn(i,n)), sup=sup, tag=tag+'-'+name)
        if not ok: okall=False; break
    if okall:
        # touch down slowly until contact
        for k in range(30):
            z=0.004-0.0004*(k+1)
            o,ok=S.run(o,1,lambda i: com, feet_fn=mk(lambda i: f0+np.array([0,dy,z])), sup=sup, tag='')
            if o['foot'][slider[:-1]]['force_N']>60: break
        print(tag,'touchdown z',round(z,4),'F',o['foot'][slider[:-1]]['force_N'])
    else:
        # emergency: put foot down where it is
        rel,_,_=rel_feet(o)
    ctl.stiff(); robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
    S.C.Kp,S.C.Kd,S.C.Kr,S.C.Krd=2.0,0.5,1.0,0.2
    rel,yl,yr=rel_feet(o)
    if slider=='left_': S.feet['left_']=S.feet['right_']+np.array([rel[0],rel[1],0.0])
    else: S.feet['right_']=S.feet['left_']-np.array([rel[0],rel[1],0.0])
    print(tag,'measured rel',rel.round(4),'yaws',round(yl,3),round(yr,3))
    o,ok2=shift_to(S,o,mid(S),n=150,tag=tag+'-recenter')
    return o, okall and ok2
'''
s=open('walk.py').read()
if 'def step(' not in s: open('walk.py','a').write(code)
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

