from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();print('INDEX_CONTACT_CHECK',{'pinch':hand_point(o,'right').tolist(),'index_abduction_actual':o['joint_pos']['right_index_MCP_AA'],'index_abduction_target':.29,'waist':{j:o['joint_pos'][j] for j in WAIST_JOINTS}})
s=robot.move_joints({'right_index_MCP_FE':.50,'right_index_PIP':.35,'right_index_MCP_AA':.29,'right_index_DIP':.03},1.0,intent='Open the index farther outward to clear its pad from the cube edge',expect='The index moves away from the cube; the arm may settle downward as contact unloads; thumb stays open and the cube remains on the table without lateral pushing',watch=True)
avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0)
print('WIDE_OPEN_RESULT',{'pinch':hand_point(s,'right').tolist(),'cube_mean':avg.tolist(),'pinch_error':(hand_point(s,'right')-avg).tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad'],'waist':{j:s['joint_pos'][j] for j in WAIST_JOINTS},'thumb_tip':s['bodies']['right_thumb_DP'],'index_tip':s['bodies']['right_index_DP'],'index':{j:s['joint_pos'][j] for j in HAND_JOINTS['right']['index']}})
