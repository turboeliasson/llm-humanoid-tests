from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o = robot.observe()
q = dict(o['joint_pos'])
joints = ARM_JOINTS['right']
cube = np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(5)], axis=0)
print('CUBE_MEAN', cube)
print('INITIAL_LOCAL_TIPS', {f: (np.linalg.inv(kin.fk(q, 'right_hand_C_MC')) @ np.r_[o['bodies']['right_'+f+'_DP'],1])[:3].tolist() for f in ['thumb','index','middle','ring','pinky']})
for name, p in [('hover',cube + [0,0,0.075]),('grasp',cube),('lift',cube + [0,0,0.14])]:
    t,e = kin.ik_position(q,'right_hand_C_MC',p,joints,PALM_POINT['right'])
    q.update(t)
    print(name, 'ERROR',e,'Q',[q[j] for j in joints], 'MARGIN',min(min(q[j]-kin.limits[j][0],kin.limits[j][1]-q[j]) for j in joints))
    print('R',kin.fk(q,'right_hand_C_MC')[:3,:3])
    print('ELBOW',kin.position(q,'right_elbow_link',[0,0,0]))
