from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

samples=[robot.observe() for _ in range(9)]
positions=np.array([s['perceived_objects']['orange_cube']['position'] for s in samples]);mean=positions.mean(axis=0);o=samples[-1];tipmin=min(o['bodies']['right_'+f+'_DP'][2] for f in ['thumb','index','middle','ring','pinky'])
state={'watchdog_reported_horizontal_cube_change_mm':7,'prior_cube_average_m':[-.05994,-.1514,1.06],'new_cube_average_m':mean.tolist(),'new_cube_std_mm':(positions.std(axis=0)*1000).tolist(),'averaged_horizontal_change_mm':float(np.linalg.norm(mean[:2]-np.array([-.05994,-.1514]))*1000),'lowest_fingertip_z_m':tipmin,'cube_top_z_m':float(mean[2]+.025),'lowest_fingertip_clearance_above_cube_top_mm':float((tipmin-mean[2]-.025)*1000),'pinch_point_m':hand_point(o,'right').tolist(),'arm_tracking_error_rad':o['arm_tracking_error_max_rad']}
print('STOP_DIAGNOSIS',state)
print('JEV',jev.ask(state,{'stationary':('noul','Do the averaged observations support that the cube is stationary, with the prior single-frame watchdog displacement caused by vision noise?'),'resume':('choice','What is justified by these measured clearances and averaged observations?',{'resume':'Resume a watched slow vertical descent with explicit vision-noise tolerance','wait':'Remain stationary because object displacement or contact is unresolved'})}))
