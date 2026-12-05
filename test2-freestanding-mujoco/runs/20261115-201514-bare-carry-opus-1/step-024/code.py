import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
def leg_ff(o):
    """gravity-support feedforward: tau = -J^T F for each leg, using measured sole force (vertical, world) at sole centre"""
    q=o['joint_pos']; R=kin.qmat(o['imu']['quat_wxyz'])
    tau={}
    for s,side in [('left_','left'),('right_','right')]:
        F=o['foot'][side]['force_N']
        js=ctl.legj(s)
        Rb,p0=ctl.sole_rel(q,s)
        J=np.zeros((3,6)); qq=dict(q)
        for i,j in enumerate(js):
            qq[j]=q[j]+1e-5; _,p1=ctl.sole_rel(qq,s); qq[j]=q[j]
            J[:,i]=(p1-p0)/1e-5
        Fp=R.T@np.array([0,0,F])
        t=-J.T@Fp
        for i,j in enumerate(js):
            if any(k in j for k in ['hip_pitch','hip_roll','knee']): tau[j]=float(t[i])
            else: tau[j]=0.0
    return tau
'''
s=open('walk.py').read()
if 'def leg_ff' not in s:
    s=s.replace("class Shuffler:", code+"\nclass Shuffler:")
    s=s.replace("            robot.command(q=cmd); o=robot.step(1)\n            cw,tot=cop_world(o,feet)",
                "            tau=leg_ff(o) if self.ff else {}\n            robot.command(q=cmd, tau=tau); o=robot.step(1)\n            cw,tot=cop_world(o,feet)")
    s=s.replace("        self.extra={}  # joint overrides (arms etc.)","        self.extra={}  # joint overrides (arms etc.)\n        self.ff=True")
    s=s.replace("print(tag,i,round(o['time'],2),'FL',o['foot']['left']['force_N'],'FR',o['foot']['right']['force_N'],'copw'",
                "print(tag,i,round(o['time'],2),'FL',o['foot']['left']['force_N'],'FR',o['foot']['right']['force_N'],'cL',o['foot']['left']['cop_xy_in_sole'],'cR',o['foot']['right']['cop_xy_in_sole'],'copw'")
    open('walk.py','w').write(s)
import walk, ctl, kin, numpy as np, json
from robot_sdk import robot
robot.reset()
o=robot.observe(); print('reset t', o['time'])
ctl.stiff()
robot.set_gains(kp={'left_ankle_roll_joint':600,'right_ankle_roll_joint':600}, kd={'left_ankle_roll_joint':8,'right_ankle_roll_joint':8})
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
C=ctl.Ctl()
o=ctl.run(C,o,75,lambda i:(qn,np.eye(3),'both'),every=25,tag='land')
print('ff sample', {k:round(v,1) for k,v in walk.leg_ff(o).items() if v!=0})
print('torques', {k:round(o['joint_torque'][k],1) for k in ctl.legj('left_')})
P=walk.Posture(qn,[0,0,1.0085])
feet={k:v.copy() for k,v in walk.FEET0.items()}
S=walk.Shuffler(C,P,feet,pelz=1.0085,every=25)
mid=lambda f:(f['left_'][:2]+f['right_'][:2])/2
m0=mid(feet); S._lastcom=m0
o,ok=S.run(o,50,lambda i:m0,tag='settle')
def shift_to(o, frac_left, n=150, tag='shift'):
    start=np.asarray(S._lastcom)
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
o,ok=shift_to(o,0.2,tag='toR')
if ok: o,ok=S.run(o,40,lambda i:S._lastcom,tag='holdR')
if ok: o,ok,rel=slide(o,'left_',0.12,tag='slideL')
if ok:
    S.feet['left_']=S.feet['right_']+np.array([rel[0],rel[1],0.0])
    o,ok=shift_to(o,0.8,n=200,tag='toL')
if ok: o,ok=S.run(o,40,lambda i:S._lastcom,tag='holdL')
if ok: o,ok,rel=slide(o,'right_',0.12,tag='slideR')
if ok:
    S.feet['right_']=S.feet['left_']-np.array([rel[0],rel[1],0.0])
    o,ok=shift_to(o,0.5,tag='toMid')
if not ok:
    o,_=S.run(o,75,lambda i:mid(S.feet),tag='recover')
print('ok',ok,'feet',{k:v.round(3) for k,v in S.feet.items()},'odom',o['odometry'],'t',o['time'])
json.dump({k:list(map(float,v)) for k,v in S.feet.items()},open('feet_walk.json','w'))

