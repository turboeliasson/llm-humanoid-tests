import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
import numpy as np, kin, ctl, json
from robot_sdk import robot
ARM=['shoulder_pitch_joint','shoulder_roll_joint','shoulder_yaw_joint','elbow_joint','wrist_roll_joint','wrist_pitch_joint','wrist_yaw_joint']
def armj(s): return [s+j for j in ARM]
PINCH_C = np.array([0.188,-0.082,0.024])   # pinch center in wrist_yaw frame (left); right hand mirrored in y? computed separately
def hand_R(psi, side='left'):
    # palm down (wrist -y -> world down), fingers (wrist x) horizontal at yaw psi
    x=np.array([np.cos(psi),np.sin(psi),0.]); y=np.array([0,0,1.]) if side=='left' else np.array([0,0,-1.])
    z=np.cross(x,y); return np.column_stack([x,y,z])
def limits(): return {j: robot.limits[j] for j in robot.JOINTS}
def wb(q_init, feet, pel_z, pel_R, com_xy, arm_tasks, free, iters=4, wb_reg=None):
    """feet: {'left_':(p,R),'right_':(p,R)} world sole poses. arm_tasks: list of kin.ik tasks in world frame.
    free: list of joints for arm/waist IK. Returns q, pel_p, err"""
    q=dict(q_init); pel=np.array([com_xy[0],com_xy[1],pel_z],float)
    lim=limits(); err=0
    for it in range(iters):
        if arm_tasks:
            q,err=kin.ik(q, free, arm_tasks, base_p=pel, base_R=pel_R, iters=60, lam=1e-4, limits=lim)
        for s in ['left_','right_']:
            p,R=feet[s]
            ql,e2=ctl.leg_ik(s, pel_R.T@(p-pel), pel_R.T@R, q)
            q.update(ql)
        T=kin.fk(q,pel,pel_R); c=kin.com(T)
        pel[:2]+= np.asarray(com_xy)-c[:2]
    return q, pel, err
'''
open('plan.py','w').write(code)
import plan, kin, ctl, numpy as np, json
from robot_sdk import robot
o=robot.observe()
q0={j:o['joint_pos'][j] for j in robot.JOINTS}
q0.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'head_pitch_joint':0.45})
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint','head_yaw_joint']: q0[k]=0.0
g=json.load(open('grasp.json'))
TH=['thumb_CMC_FE','thumb_CMC_AA','thumb_MCP_FE','thumb_MCP_AA','thumb_IP']
FG=lambda f: [f+'_MCP_FE',f+'_PIP',f+'_DIP']
names=TH+FG('index')+FG('middle')
for j,v in zip(names,g['0.075']): q0['lh_left_'+j]=v
# right hand mirrored? check right pinch center with the same joint values
for j,v in zip(names,g['0.075']): q0['rh_right_'+j]=v
T=kin.fk(q0)
for s in ['left','right']:
    Rw,pw=T[s+'_wrist_yaw_link']
    pt=kin.point(T,s+'_thumb_tip'); pi=kin.point(T,s+'_index_tip'); pm=kin.point(T,s+'_middle_tip')
    print(s,'pinch center in wrist', (Rw.T@((pt+(pi+pm)/2)/2-pw)).round(3))
feet={'left_':(np.array([0.0125,0.1044,0.0]),np.eye(3)),'right_':(np.array([0.0118,-0.1038,0.0]),np.eye(3))}
cube=np.array([0.40,-0.169,1.025])
for side, psi in [('left',0.0),('left',-0.4),('right',0.0),('right',0.4)]:
    Rh=plan.hand_R(psi, side)
    pc=np.array([0.188,-0.082,0.024]) if side=='left' else np.array([0.188,0.082,0.024])
    for dz in [0.0,0.08]:
        target = cube + np.array([0,0,dz]) - Rh@pc
        tasks=[('lpos',side+'_wrist_yaw_link',target,1.0),('lrot',side+'_wrist_yaw_link',Rh,0.3)]
        for pz in [0.96,0.90]:
            free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
            q,pel,err=plan.wb(q0,feet,pz+0.0215,np.eye(3),[0.0,0.0],tasks,free)
            print(side,psi,'dz',dz,'pelz',pz,'err',round(err,4),'pel',pel.round(3),{k:round(q[k],2) for k in free})

