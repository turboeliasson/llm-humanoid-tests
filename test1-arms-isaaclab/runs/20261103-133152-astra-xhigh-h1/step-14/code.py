from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();print('BEFORE_RETREAT','waist',{j:o['joint_pos'][j] for j in WAIST_JOINTS},'pinch',hand_point(o,'right').tolist(),'arm',{j:o['joint_pos'][j] for j in ARM_JOINTS['right']})
hover=dict(zip(ARM_JOINTS['right'],[-1.0977549414,-.0967079544,-.0356364776,.6592844548,1.420618749,-.1519316649,-.9229374932]))
s=robot.move_joints(hover,2.0,intent='Retreat the open right hand upward after detecting index contact and cube displacement',expect='The fingers release contact and rise clear; the cube remains on the table; no further lateral pushing',watch=True)
print('RETREAT',s)
print('PINCH',hand_point(s,'right').tolist())
print('THUMB_LIMITS',{j:kin.limits[j] for j in HAND_JOINTS['right']['thumb']})
print('CUBE_MEAN',np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0).tolist())
