import os, sys
sys.path.insert(0, os.getcwd())
from robot_sdk import robot
import numpy as np, kin
o = robot.observe()
q = o['joint_pos']
R = kin.qmat(o['imu']['quat_wxyz'])
T = kin.fk(q, (0,0,0), R)
pts = ['left_sole_toe_in','left_sole_toe_out','left_sole_heel_in','left_sole_heel_out','right_sole_toe_in','right_sole_toe_out','right_sole_heel_in','right_sole_heel_out']
P = {p: kin.point(T,p) for p in pts}
zmin = min(v[2] for v in P.values())
base = np.array([o['odometry']['x'], o['odometry']['y'], -zmin])
T = kin.fk(q, base, R)
for p in pts+['left_palm','right_palm','left_index_tip','right_index_tip','left_thumb_tip','right_thumb_tip']:
    print(p, kin.point(T,p).round(3))
print('com', kin.com(T).round(3), 'pelvis', base.round(3))
for l in ['left_elbow_link','right_elbow_link','left_wrist_yaw_link','right_wrist_yaw_link','torso_link','head_yaw_link']:
    print(l, T[l][1].round(3))
# lowest points of all links
print('touch', o['touch'])
print('time', o['time'])
c = robot.camera()
robot.show(c['rgb'], 'cam')
d = c['depth_m']; print('depth range', np.nanmin(d), np.nanmax(d), 'time', c['time'])
np.save('cam_rgb.npy', c['rgb']); np.save('cam_depth.npy', d)

