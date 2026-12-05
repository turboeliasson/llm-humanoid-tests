import os, sys
sys.path.insert(0, os.getcwd())
import kin, plan, ctl, numpy as np, json
from robot_sdk import robot
o=robot.observe()
q0={j:o['joint_pos'][j] for j in robot.JOINTS}
q0.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'head_pitch_joint':0.45,'head_yaw_joint':0})
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']: q0[k]=0.0
q0.update(plan.PINCH['right']['closed']['q'])
lim={j:robot.limits[j] for j in robot.JOINTS}
def legcheck(q):
    bad=[]
    for j in ctl.legj('left_')+ctl.legj('right_'):
        lo,hi=lim[j]
        if q[j]<lo+0.02 or q[j]>hi-0.02: bad.append((j,round(q[j],2)))
    return bad
results=[]
for Ly in [0.5,0.6,0.7]:
    feet={'left_':(np.array([0.012,Ly,0.0]),np.eye(3)),'right_':(np.array([0.012,-0.104,0.0]),np.eye(3))}
    for pz in [0.92,0.86]:
        for wl in [0.5,0.7]:
            comy = wl*Ly+(1-wl)*(-0.104)
            # hand target: pinch center at (0,1.32,1.0); reach as far as possible
            tgt=np.array([0.0,1.32,1.0])
            Rw0=np.eye(3)
            def tasks_for():
                return [('pos','right_middle_tip',tgt,1.0),('jnt','waist_pitch_joint',0.0,0.02),('jnt','waist_roll_joint',0.0,0.02),('jnt','right_elbow_joint',0.3,0.01)]
            free=plan.armj('right_')[:6]+['waist_yaw_joint','waist_pitch_joint','waist_roll_joint']
            q,pel,err=plan.wb(q0,feet,pz+0.0215,np.eye(3),[0.01,comy],tasks_for(),free,iters=5)
            T=kin.fk(q,pel,np.eye(3))
            pt=kin.point(T,'right_thumb_tip'); pm=kin.point(T,'right_middle_tip'); pc=(pt+pm)/2
            c=kin.com(T)
            print('Ly',Ly,'pz',pz,'wl',wl,'pel',pel.round(3),'pinch',pc.round(3),'com',c.round(3),'legbad',legcheck(q),'knees',round(q['left_knee_joint'],2),round(q['right_knee_joint'],2), {k.replace('right_',''):round(q[k],2) for k in free})
            results.append((Ly,pz,wl,pc[1]))

