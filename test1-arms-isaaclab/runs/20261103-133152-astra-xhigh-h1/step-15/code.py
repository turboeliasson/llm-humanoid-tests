from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0);print('RETREAT_STOP_REVIEW',{'cube_average_m':avg.tolist(),'prior_average_m':[-.04957,-.14981,1.05879],'prior_watchdog_shift_mm':5,'prior_watchdog_hand_motion_mm':0,'index_PIP_actual_rad':o['joint_pos']['right_index_PIP'],'index_PIP_target_rad':.55})
hover=dict(zip(ARM_JOINTS['right'],[-1.0977549414,-.0967079544,-.0356364776,.6592844548,1.420618749,-.1519316649,-.9229374932]))
s=robot.move_joints(hover,1.8,intent='Lift the open hand clear to relieve the measured index-finger contact',expect='The open hand rises and contact deflection decreases; the cube stays supported by the table, allowing a few millimetres of settling and vision noise during release; no large lateral displacement or lift of the cube',watch=True)
print('RETREAT_RESULT',{'time':s['sim_time'],'pinch':hand_point(s,'right').tolist(),'cube':s['perceived_objects'],'watchdog':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad'],'waist':{j:s['joint_pos'][j] for j in WAIST_JOINTS},'index':{j:s['joint_pos'][j] for j in HAND_JOINTS['right']['index']}})
