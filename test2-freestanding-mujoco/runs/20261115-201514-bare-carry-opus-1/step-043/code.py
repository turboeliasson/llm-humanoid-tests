import os, sys
sys.path.insert(0, os.getcwd())
import seq, task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
ctl.set_yaw0(0.0)
json.dump({'left_sole':list(walk.FEET0['left_']),'right_sole':list(walk.FEET0['right_'])},open('feet.json','w'))
json.dump({k:list(map(float,v)) for k,v in walk.FEET0.items()},open('feet_walk.json','w'))
# ---------- offline: check arc geometry for toss
o=robot.observe()
q=dict(o['joint_pos'])
for wr in [-0.25,0.25]:
    qq=dict(q); qq.update({'waist_roll_joint':wr,'left_shoulder_pitch_joint':0.0,'left_shoulder_roll_joint':1.2,'left_shoulder_yaw_joint':0.0,'left_elbow_joint':0.0})
    T=kin.fk(qq,(0,0,1.0),np.eye(3)); print('waist roll',wr,'L shoulder',T['left_shoulder_roll_link'][1].round(3),'pinch',((kin.point(T,'left_thumb_tip')+kin.point(T,'left_index_tip'))/2).round(3))
for phi in [0.4,0.8,1.2,1.6,2.0]:
    qq=dict(q); qq.update({'waist_roll_joint':0.0,'left_shoulder_pitch_joint':0.0,'left_shoulder_roll_joint':phi,'left_shoulder_yaw_joint':0.0,'left_elbow_joint':0.0})
    T=kin.fk(qq,(0,0,1.0),np.eye(3)); print('phi',phi,'pinch',((kin.point(T,'left_thumb_tip')+kin.point(T,'left_index_tip'))/2).round(3),'palm',kin.point(T,'left_palm').round(3))

