from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('RELEASE_STOP_REVIEW',{'cube_average_m':avg.tolist(),'prior_cube_before_release_m':[-.0196,-.1344,1.0734],'assessment':'Cube has fallen off the index onto the tabletop; finish finger retraction before moving the arm.'})
s=robot.move_joints({'right_index_MCP_FE':1.4,'right_index_PIP':1.5,'right_index_DIP':1.2},.8,intent='Finish curling the index away after the cube has settled off it',expect='The index retracts into the palm while the cube stays resting on the table; no new contact with the cube',watch=True)
print('FINGER_RELEASE',{'watch':s.get('watchdog',{}),'cube':s['perceived_objects'],'index_tip':s['bodies']['right_index_DP']})
if not s.get('watchdog',{}).get('stopped',False):
 hover=dict(zip(ARM_JOINTS['right'],[-1.6932306235,.1420360707,-1.6340048971,.6869671640,1.8860795294,-.4159999156,-.9383507643]))
 s=robot.move_joints(hover,1.8,intent='Raise the cleared hand to hover before changing waist orientation',expect='The curled fingers and open thumb move upward without touching the resting cube or table',watch=True)
 print('CLEAR_HOVER',{'pinch':hand_point(s,'right').tolist(),'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0).tolist(),'watch':s.get('watchdog',{}),'waist':{j:s['joint_pos'][j] for j in WAIST_JOINTS}})
