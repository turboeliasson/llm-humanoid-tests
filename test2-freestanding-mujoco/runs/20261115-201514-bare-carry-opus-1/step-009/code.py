import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
import numpy as np, kin, json
from robot_sdk import robot
LEGJ=['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint','ankle_pitch_joint','ankle_roll_joint']
def legj(s): return [s+j for j in LEGJ]
def _path(end):
    p=[]; n=end
    while n is not None: p.append(n); n=kin.LINKS[n]['parent']
    return p[::-1]
PATH={s:_path(s+'ankle_pitch_link') for s in ['left_','right_']}
SOLE_OFF={s:np.array(kin.POINTS[s+'sole']['pos_in_link'],float) for s in ['left_','right_']}
def fk_path(q, path):
    R=np.eye(3); p=np.zeros(3)
    for n in path[1:]:
        pos,Rf=kin.FIXED[n]; p=p+R@pos; R=R@Rf
        j=kin.LINKS[n].get('joint')
        if j:
            Rj=kin.axang(j['axis_in_link'], q[j['name']]); anc=np.array(j['anchor_in_link'],float)
            p=p+R@(anc-Rj@anc); R=R@Rj
    return R,p
def sole_rel(q, s):
    R,p=fk_path(q,PATH[s]); return R, p+R@SOLE_OFF[s]
def leg_ik(s, p_rel, R_rel, qg, iters=40):
    js=legj(s); q=dict(qg); x=np.array([q[j] for j in js])
    def res(x):
        for j,v in zip(js,x): q[j]=v
        R,p=sole_rel(q,s)
        return np.concatenate([p_rel-p, kin.rot_err(R,R_rel)])
    for it in range(iters):
        r=res(x)
        if np.linalg.norm(r)<1e-7: break
        J=np.zeros((6,6))
        for i in range(6):
            xx=x.copy(); xx[i]+=1e-6; J[:,i]=(r-res(xx))/1e-6
        dx=np.linalg.solve(J.T@J+1e-8*np.eye(6), J.T@r)
        x=x+dx
    res(x)
    return {j:q[j] for j in js}, np.linalg.norm(r)

def stiff(swing=None):
    kp={}; kd={}
    for s in ['left_','right_']:
        for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint']:
            kp[s+j]=1000; kd[s+j]=25
        if s==swing:
            kp[s+'ankle_pitch_joint']=200; kd[s+'ankle_pitch_joint']=4
            kp[s+'ankle_roll_joint']=150; kd[s+'ankle_roll_joint']=3
        else:
            kp[s+'ankle_pitch_joint']=500; kd[s+'ankle_pitch_joint']=10
            kp[s+'ankle_roll_joint']=300; kd[s+'ankle_roll_joint']=6
    for j in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']:
        kp[j]=1500; kd[j]=50
    robot.set_gains(kp=kp, kd=kd)

def com_and_soles(q, Rpel):
    T=kin.fk(q,(0,0,0),Rpel)
    c=kin.com(T)
    sl=kin.point(T,'left_sole'); sr=kin.point(T,'right_sole')
    return c, sl, sr, T

def support_pt(sl, sr, sup):
    if sup=='left': return sl
    if sup=='right': return sr
    w = 0.5 if sup=='both' else sup   # numeric = weight on left
    return w*sl+(1-w)*sr

class Ctl:
    def __init__(self, Kp=2.0, Kd=0.5, Kr=1.0, Krd=0.2):
        self.Kp,self.Kd,self.Kr,self.Krd=Kp,Kd,Kr,Krd
        self.prev=None; self.v=np.zeros(2); self.log=[]
        self.q_plan=None
    def tick(self, o, q_plan, R_plan, sup, extra_ankle=(0,0)):
        """q_plan: full dict of planned joint targets; R_plan: planned pelvis orientation (world).
        sup: 'both','left','right' or weight. returns command dict"""
        q=o['joint_pos']; Ra=kin.qmat(o['imu']['quat_wxyz'])
        ca,sla,sra,_=com_and_soles(q,Ra)
        cp,slp,srp,_=com_and_soles(q_plan,R_plan)
        da=ca-support_pt(sla,sra,sup); dp=cp-support_pt(slp,srp,sup)
        e=(da-dp)[:2]
        if self.prev is None: self.prev=e
        vr=(e-self.prev)/0.02; self.prev=e
        self.v=0.6*self.v+0.4*vr
        cmd=dict(q_plan)
        sides = ['left_','right_'] if not isinstance(sup,str) or sup=='both' else [sup+'_']
        for s in sides:
            cmd[s+'ankle_pitch_joint']=q_plan[s+'ankle_pitch_joint']+self.Kp*e[0]+self.Kd*self.v[0]+extra_ankle[0]
            if sup in ('left','right'):
                cmd[s+'ankle_roll_joint']=q_plan[s+'ankle_roll_joint']-self.Kr*e[1]-self.Krd*self.v[1]+extra_ankle[1]
        self.e=e; self.da=da
        return cmd
'''
open('ctl.py','w').write(code)
import importlib, ctl, kin
from robot_sdk import robot
import numpy as np
r = robot.reset()
o = robot.observe()
print('t', o['time'], o['foot'])
ctl.stiff()
q0 = {j: o['joint_pos'][j] for j in robot.JOINTS}
q0.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25})
C = ctl.Ctl()
R0=np.eye(3)
robot.command(q=q0)
for i in range(200):
    cmd = C.tick(o, q0, R0, 'both')
    robot.command(q={k:cmd[k] for k in ctl.legj('left_')+ctl.legj('right_')})
    o = robot.step(1)
    if i%10==0:
        print(round(o['time'],2), o['foot']['left']['force_N'], o['foot']['right']['force_N'], 'p', round(o['imu']['pitch'],4),'r', round(o['imu']['roll'],4), 'copL', o['foot']['left']['cop_xy_in_sole'], 'copR', o['foot']['right']['cop_xy_in_sole'], 'e', np.round(C.e,4), 'v', np.round(C.v,3), 'da', np.round(C.da,3))

