import os, sys
sys.path.insert(0, os.getcwd())
import kin, plan, ctl, numpy as np, json
from robot_sdk import robot
o=robot.observe()
q0={j:o['joint_pos'][j] for j in robot.JOINTS}
q0.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'head_pitch_joint':0.45,'head_yaw_joint':0})
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']: q0[k]=0.0
q0.update(plan.PINCH['right']['open']['q']); q0.update(plan.PINCH['left']['open']['q'])
feet={'left_':(np.array([0.0125,0.1044,0.0]),np.eye(3)),'right_':(np.array([0.0118,-0.1038,0.0]),np.eye(3))}
for side in ['right','left']:
    for y in [-0.17,-0.05,0.05,0.12,0.2]:
        best=None
        for comy in [-0.06,0.0,0.06]:
            for x in [0.40,0.45]:
                Rh=plan.pinch_frame_R([1,0,0], side)
                c=plan.PINCH[side]['open']['c']
                target=np.array([x,y,1.03])-Rh@c
                tasks=[('lpos',side+'_wrist_yaw_link',target,1.0),('lrot',side+'_wrist_yaw_link',Rh,0.3),('jnt','waist_yaw_joint',0.0,0.02),('jnt','waist_pitch_joint',0.0,0.03)]
                free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
                q,pel,err=plan.wb(q0,feet,0.96+0.0215,np.eye(3),[0.0,comy],tasks,free,iters=3)
                T=kin.fk(q,pel,np.eye(3)); pe=np.linalg.norm(T[side+'_wrist_yaw_link'][1]-target); re=np.linalg.norm(kin.rot_err(T[side+'_wrist_yaw_link'][0],Rh))
                sc=pe+0.05*re
                if best is None or sc<best[0]: best=(sc,pe,re,comy,x,{k.replace(side+'_',''):round(q[k],2) for k in free})
        print(side,'y',y,'poserr',round(best[1],4),'roterr',round(best[2],3),'comy',best[3],'x',best[4],best[5])

