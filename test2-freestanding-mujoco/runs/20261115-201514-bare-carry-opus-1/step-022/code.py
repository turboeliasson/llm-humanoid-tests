import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
def cop_world(o, feet_now):
    tot=0; s=np.zeros(2)
    for side in ['left','right']:
        f=o['foot'][side]; F=f['force_N']
        if F>1 and f['cop_xy_in_sole'] is not None:
            s+=F*(np.asarray(feet_now[side+'_'][:2])+np.asarray(f['cop_xy_in_sole'])); tot+=F
    return (s/tot if tot>0 else None), tot
def rel_feet(o):
    q=o['joint_pos']; R=kin.qmat(o['imu']['quat_wxyz'])
    T=kin.fk(q,(0,0,0),R)
    pl=kin.point(T,'left_sole'); pr=kin.point(T,'right_sole')
    yl=np.arctan2(kin.point_R(T,'left_sole')[1,0],kin.point_R(T,'left_sole')[0,0]); yr=np.arctan2(kin.point_R(T,'right_sole')[1,0],kin.point_R(T,'right_sole')[0,0])
    return pl-pr, yl, yr
class Shuffler:
    def __init__(self, C, P, feet, pelz=1.0, every=25):
        self.C=C; self.P=P; self.feet=feet; self.pelz=pelz; self.adj=np.zeros(2); self.every=every
        self.extra={}  # joint overrides (arms etc.)
    def run(self, o, n, com_fn, feet_fn=None, sup='both', tag='', ki=0.015):
        for i in range(n):
            feet = feet_fn(i) if feet_fn else self.feet
            com = np.asarray(com_fn(i),float)
            qp = self.P.solve(feet, com+self.adj, self.pelz)
            qp.update(self.extra)
            cmd=self.C.tick(o,qp,np.eye(3),sup)
            robot.command(q=cmd); o=robot.step(1)
            cw,tot=cop_world(o,feet)
            if cw is not None and tot>300:
                self.adj[1]=np.clip(self.adj[1]+ki*(com[1]-cw[1]),-0.03,0.03)
            if self.every and (i%self.every==0 or i==n-1):
                print(tag,i,round(o['time'],2),'FL',o['foot']['left']['force_N'],'FR',o['foot']['right']['force_N'],'copw',None if cw is None else np.round(cw,3),'comT',np.round(com,3),'adj',np.round(self.adj,3),'r',round(o['imu']['roll'],3),'p',round(o['imu']['pitch'],3),'e',np.round(self.C.e,3))
            if abs(o['imu']['roll'])>0.12 or abs(o['imu']['pitch'])>0.2:
                print('ABORT tilt'); return o, False
        return o, True
'''
s=open('walk.py').read()
if 'class Shuffler' not in s: open('walk.py','a').write(code)
import importlib, walk, ctl, kin, numpy as np
from robot_sdk import robot
robot.reset()
o=robot.observe(); print('reset t', o['time'])
ctl.stiff()
robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
C=ctl.Ctl()
o=ctl.run(C,o,50,lambda i:(qn,np.eye(3),'both'),every=25,tag='land')
P=walk.Posture(qn,[0,0,1.0085])
feet={k:v.copy() for k,v in walk.FEET0.items()}
S=walk.Shuffler(C,P,feet,pelz=1.0)
mid=lambda f:(f['left_'][:2]+f['right_'][:2])/2
# lower pelvis slightly to 1.0
m0=mid(feet)
o,ok=S.run(o,50,lambda i:m0,tag='settle')
def shift_to(o, frac_left, n=100, tag='shift'):
    a=S.P.pel[:2].copy()  # approximate start
    start=np.asarray(S._lastcom) if hasattr(S,'_lastcom') else mid(S.feet)
    target=frac_left*S.feet['left_'][:2]+(1-frac_left)*S.feet['right_'][:2]
    S._lastcom=target
    return S.run(o,n,lambda i: start+(target-start)*ctl.smooth((i+1)/n),tag=tag)
def slide(o, slider, dy, n=150, tag='slide'):
    f0=S.feet[slider].copy(); com=np.asarray(S._lastcom)
    def ff(i):
        f=dict(S.feet); f[slider]=f0+np.array([0,dy*ctl.smooth((i+1)/n),0]); return f
    o,ok=S.run(o,n,lambda i: com,feet_fn=ff,tag=tag)
    S.feet[slider]=f0+np.array([0,dy,0])
    rel,yl,yr=walk.rel_feet(o)
    print('after slide rel L-R', rel.round(4),'yaw L',round(yl,3),'R',round(yr,3),'planned rel',(S.feet['left_']-S.feet['right_']).round(4))
    return o,ok,rel
S._lastcom=m0
o,ok=shift_to(o,0.15,tag='toR')
if ok: o,ok,rel=slide(o,'left_',0.12,tag='slideL')
if ok:
    # update left foot estimate from measured relative position
    S.feet['left_']=S.feet['right_']+np.array([rel[0],rel[1],0.0])
    o,ok=shift_to(o,0.85,n=150,tag='toL')
if ok: o,ok,rel=slide(o,'right_',0.12,tag='slideR')
if ok:
    S.feet['right_']=S.feet['left_']-np.array([rel[0],rel[1],0.0])
    o,ok=shift_to(o,0.5,tag='toMid')
print('ok',ok,'feet',{k:v.round(3) for k,v in S.feet.items()},'odom',o['odometry'],'t',o['time'])
json_feet={k:list(map(float,v)) for k,v in S.feet.items()}
import json; json.dump(json_feet,open('feet_walk.json','w'))

