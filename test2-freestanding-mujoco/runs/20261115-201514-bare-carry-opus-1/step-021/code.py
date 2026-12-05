import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
import numpy as np, kin, ctl, plan, json
from robot_sdk import robot
FEET0={'left_':np.array([0.0125,0.1044,0.0]),'right_':np.array([0.0118,-0.1038,0.0])}
def nominal(o):
    q={j:o['joint_pos'][j] for j in robot.JOINTS}
    q.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25})
    for k in ctl.legj('left_')+ctl.legj('right_'):
        if 'pitch' not in k and 'knee' not in k: q[k]=0.0
    for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint','head_yaw_joint']: q[k]=0.0
    q['head_pitch_joint']=0.45
    return q
class Posture:
    def __init__(self, q, pel):
        self.q=dict(q); self.pel=np.array(pel,float)
    def solve(self, feet, com_xy, pelz, R=np.eye(3), iters=3):
        """feet: {'left_':p,'right_':p} world sole centres (flat). updates legs and pelvis xy so COM is at com_xy"""
        self.pel[2]=pelz
        for it in range(iters):
            for s in ['left_','right_']:
                ql,e=ctl.leg_ik(s, R.T@(np.asarray(feet[s])-self.pel), R.T, self.q, iters=10)
                self.q.update(ql)
            T=kin.fk(self.q,self.pel,R); c=kin.com(T)
            err=np.asarray(com_xy)-c[:2]
            self.pel[:2]+=err
            if np.linalg.norm(err)<2e-4: break
        return dict(self.q)
def swing_gains(swing):
    ctl.stiff(swing=swing)
'''
open('walk.py','w').write(code)
import walk, ctl, kin, cam, numpy as np, json
from robot_sdk import robot
robot.reset()
o=robot.observe(); print('reset t', o['time'])
ctl.stiff()
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
C=ctl.Ctl()
o=ctl.run(C,o,50,lambda i:(qn,np.eye(3),'both'),every=25,tag='land')
# planner init
P=walk.Posture(qn,[0,0,1.0085])
feet={k:v.copy() for k,v in walk.FEET0.items()}
mid=(feet['left_'][:2]+feet['right_'][:2])/2
q0=P.solve(feet,mid,1.0085)
print('pel init',P.pel.round(4))
def phase(o, n, fn, sup, tag, every=10):
    for i in range(n):
        qp=fn(i)
        cmd=C.tick(o,qp,np.eye(3),sup)
        robot.command(q=cmd); o=robot.step(1)
        if i%every==0 or i==n-1:
            fl=o['foot']['left']; fr=o['foot']['right']
            print(tag,i,round(o['time'],2),'FL',fl['force_N'],'FR',fr['force_N'],'copR',fr['cop_xy_in_sole'],'copL',fl['cop_xy_in_sole'],'r',round(o['imu']['roll'],3),'p',round(o['imu']['pitch'],3),'e',np.round(C.e,4))
    return o
def test_side(o, stance, swing):
    global C
    sgn = 1 if stance=='left_' else -1
    st=feet[stance][:2]
    # shift
    o=phase(o,125,lambda i: P.solve(feet, mid+(st-mid)*ctl.smooth((i+1)/125), 1.0085),'both','shift',every=25)
    o=phase(o,25,lambda i: P.solve(feet, st, 1.0085),'both','hold',every=12)
    print('pre-lift loads FL',o['foot']['left']['force_N'],'FR',o['foot']['right']['force_N'])
    if o['foot'][swing[:-1]]['force_N']>120:
        print('swing foot still loaded; abort'); return o, False
    # lift
    C.Kp,C.Kd,C.Kr,C.Krd=3.0,0.6,6.0,1.5
    walk.swing_gains(swing)
    sup=stance[:-1]
    f2={k:v.copy() for k,v in feet.items()}
    def lift(i,n,h0,h1):
        f2[swing]=feet[swing]+np.array([0,0,h0+(h1-h0)*ctl.smooth((i+1)/n)])
        return P.solve(f2, st, 1.0085)
    o=phase(o,50,lambda i: lift(i,50,0,0.04),sup,'lift',every=10)
    o=phase(o,60,lambda i: lift(i,60,0.04,0.04),sup,'air',every=10)
    o=phase(o,50,lambda i: lift(i,50,0.04,-0.003),sup,'down',every=10)
    ctl.stiff(); C.Kp,C.Kd,C.Kr,C.Krd=2.0,0.5,1.0,0.2
    o=phase(o,10,lambda i: P.solve(feet, st, 1.0085),'both','land',every=5)
    o=phase(o,100,lambda i: P.solve(feet, st+(mid-st)*ctl.smooth((i+1)/100), 1.0085),'both','back',every=25)
    return o, True
o,ok=test_side(o,'right_','left_')
if ok and abs(o['imu']['roll'])<0.05:
    o,ok=test_side(o,'left_','right_')
print('final t',o['time'],'roll',o['imu']['roll'],'pitch',o['imu']['pitch'], o['odometry'])

