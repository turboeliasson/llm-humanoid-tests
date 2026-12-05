from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();print('STOP_REVIEW',{'cube_mean_m':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0).tolist(),'pinch_m':hand_point(o,'right').tolist(),'conclusion':'Index contact displaced and tilted the cube; release before any further arm alignment.'})
s=robot.move_joints({'right_index_MCP_FE':1.4,'right_index_PIP':1.5,'right_index_DIP':1.2},1.0,intent='Retract the index finger and let the tilted cube settle onto the table',expect='The index curls back away from the cube; the cube may settle downward by about one centimetre and then rest on the tabletop; no forceful lateral sweep',watch=True)
print('RELEASE',{'pinch':hand_point(s,'right').tolist(),'cube':s['perceived_objects'],'watch':s.get('watchdog',{})})
if not s.get('watchdog',{}).get('stopped',False):
 hover=dict(zip(ARM_JOINTS['right'],[-1.6932306235,.1420360707,-1.6340048971,.6869671640,1.8860795294,-.4159999156,-.9383507643]))
 s=robot.move_joints(hover,1.8,intent='Lift the released hand back to clear hover before replanning the approach',expect='The tucked index and open thumb stay clear of the cube, which settles on the table; isolated visual fluctuations are expected',watch=True)
 print('RETREAT',{'pinch':hand_point(s,'right').tolist(),'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0).tolist(),'watch':s.get('watchdog',{}),'waist':{j:s['joint_pos'][j] for j in WAIST_JOINTS}})
