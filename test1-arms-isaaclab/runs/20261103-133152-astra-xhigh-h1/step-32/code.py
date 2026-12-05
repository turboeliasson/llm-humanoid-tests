from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];hover=dict(zip(js,[-1.9558162266,-.2981357322,-2.2725529085,.4878342313,1.9512341177,-.4159999156,-.3709655732]));hover['waist_yaw_joint']=.30;grasp=dict(base);grasp['waist_yaw_joint']=.30;grasp.update(dict(zip(js,[-1.7130725133,-.3171170787,-2.3320381519,.7550930554,2.0669970267,-.2536808434,-.3463742934])))
opening={'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':-.20,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03,'right_index_MCP_FE':.65,'right_index_MCP_AA':.29,'right_index_PIP':.35,'right_index_DIP':.03};grasp.update(opening)
print('VERTICAL_OPEN_TIPS',{f:kin.position(grasp,'right_'+f+'_DP',[0,0,0]).tolist() for f in ['thumb','index','middle','ring','pinky']})
minclear=10.;mincube=10.;cube=np.array([-.051,-.1953,1.06])
for t in np.linspace(0,1,51):
 q=dict(base);q.update({j:float(base[j]+t*(v-base[j])) for j,v in hover.items()})
 for f in ['thumb','index','middle','ring','pinky']:
  p=kin.position(q,'right_'+f+'_DP',[0,0,0]);minclear=min(minclear,float(p[2]-1.035));mincube=min(mincube,float(np.linalg.norm(np.maximum(np.abs(p-cube)-.025,0))))
print('SWEEP_CLEARANCE',minclear,mincube)
if minclear>.045 and mincube>.025:
 s=robot.move_joints(hover,2.5,intent='Move to the more vertical grasp hover while making the planned 0.30-radian waist turn',expect='Hand stays above the cube and table throughout the checked sweep; elbow remains controlled; cube stays at rest; waist stops turning at the planned hover',watch=True)
 print('VERTICAL_HOVER',{'pinch':hand_point(s,'right').tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad'],'waist':{j:s['joint_pos'][j] for j in WAIST_JOINTS}})
 if not s.get('watchdog',{}).get('stopped',False):
  s=robot.move_joints(opening,1.0,intent='Open the thumb-index pinch in free space for the vertical approach',expect='Both pads separate while staying clear above the cube; arm and waist hold the hover',watch=True)
  print('OPEN_RESULT',{'pinch':hand_point(s,'right').tolist(),'watch':s.get('watchdog',{}),'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0).tolist(),'fingers':{f:s['bodies']['right_'+f+'_DP'] for f in ['thumb','index']}})
else:print('NO_MOTION_CLEARANCE_FAILED')
