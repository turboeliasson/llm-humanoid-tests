from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();print('CONTACT_RELEASE_BASELINE',{'pinch':hand_point(o,'right').tolist(),'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0).tolist(),'index_PIP':o['joint_pos']['right_index_PIP']})
s=robot.move_joints({'right_index_MCP_FE':1.4,'right_index_PIP':1.5,'right_index_DIP':1.2},1.0,intent='Curl the index finger back toward the palm to release its contact with the cube',expect='Index tip retracts upward and backward; cube remains table-supported and is no longer pushed; thumb stays open and arm holds position',watch=True)
print('RELEASE',{'watch':s.get('watchdog',{}),'pinch':hand_point(s,'right').tolist(),'cube':s['perceived_objects'],'index_tip':s['bodies']['right_index_DP'],'index':{j:s['joint_pos'][j] for j in HAND_JOINTS['right']['index']}})
if not s.get('watchdog',{}).get('stopped',False):
 hover=dict(zip(ARM_JOINTS['right'],[-1.0977549414,-.0967079544,-.0356364776,.6592844548,1.420618749,-.1519316649,-.9229374932]))
 s=robot.move_joints(hover,1.5,intent='Raise the hand clear after retracting the index finger',expect='All fingers stay clear of the cube; the cube remains on the table with only vision noise in its reported position',watch=True)
 print('CLEAR_HOVER',s)
 print('PINCH',hand_point(s,'right').tolist())
