from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();baseline=np.array([-.0431888889,-.1993333333,1.1996444444]);avg0=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(11)],axis=0)
print('HOLD_STOP_REVIEW',{'current_cube_average_m':avg0.tolist(),'start_of_verified_hold_m':baseline.tolist(),'averaged_drift_m':(avg0-baseline).tolist(),'prior_watchdog_report':'7 mm horizontal single-reading change, 0 mm vertical change; cube bottom 141 mm above table','verified_hold_so_far_s':1.0})
command=dict(zip(ARM_JOINTS['right'],[-2.169902655575027,-.3610301897779236,-2.347025500494784,.41336756177428424,1.7423733026271437,-.41599991559982297,-.3445390502853219]));verified=1.0
if np.linalg.norm(avg0-baseline)<.006 and avg0[2]-.025-1.035>.12:
 for attempt in range(3):
  before=robot.observe();duration=max(.5,2.2-verified)
  s=robot.move_joints(command,duration,intent='Maintain the existing stationary grip and verify the remaining hold time',expect='Arm and hand stay still by design; the cube remains pinched with its bottom about 14 cm above the table; millimetre-scale vision scatter is normal, but actual dropping or sustained slip is unexpected',watch=True)
  avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(11)],axis=0);elapsed=float(s['sim_time'])-float(before['sim_time']);wd=s.get('watchdog',{});reason=wd.get('reason_state',{})
  print('HOLD_OBSERVATION',{'elapsed_this_segment_s':elapsed,'cube_average_m':avg.tolist(),'cube_bottom_clearance_m':float(avg[2]-.025-1.035),'drift_from_hold_start_m':(avg-baseline).tolist(),'watchdog':wd})
  stable=np.linalg.norm(avg-baseline)<.006 and avg[2]-.025-1.035>.12 and np.linalg.norm(avg-hand_point(s,'right'))<.025
  if wd.get('stopped',False):
   print('WATCHDOG_REASON_REVIEW',reason)
   stable=stable and abs(reason.get('cube_moved_vertically_mm',100))<=6 and reason.get('cube_bottom_above_table_mm',0)>120 and reason.get('arm_tracking_error_deg',100)<1.5
  if not stable:print('HOLD_UNVERIFIED_REQUIRES_REVIEW');break
  verified+=elapsed
  print('VERIFIED_CONTINUOUS_HOLD_S',verified)
  if verified>=2.0:
   print('TASK_COMPLETE')
   break
else:print('HOLD_UNVERIFIED_REQUIRES_REVIEW')
