import os, sys
sys.path.insert(0, os.getcwd())
import fk, numpy as np
from robot_sdk import robot
o = robot.observe()
q0 = dict(o['joint_pos'])
kp = {}; kd = {}
for s in ('left','right'):
    for j in ['hip_pitch','hip_roll','hip_yaw','knee']:
        kp[f'{s}_{j}_joint'] = 800.0; kd[f'{s}_{j}_joint'] = 12.0
    kp[f'{s}_ankle_pitch_joint'] = 400.0; kd[f'{s}_ankle_pitch_joint'] = 4.0
    kp[f'{s}_ankle_roll_joint'] = 300.0; kd[f'{s}_ankle_roll_joint'] = 3.0
robot.set_gains(kp=kp, kd=kd)
body = [j for j in robot.JOINTS if not (j.startswith('lh_') or j.startswith('rh_'))]
robot.command(q={j: q0[j] for j in body})
log = []
for i in range(75):
    o = robot.step(1)
    if i % 5 == 0 or i < 5:
        f = o['foot']
        print(f"t={o['time']:.2f} roll={o['imu']['roll']:.4f} pitch={o['imu']['pitch']:.4f} FL={f['left']['force_N']:.0f} FR={f['right']['force_N']:.0f} copL={f['left']['cop_xy_in_sole']} copR={f['right']['cop_xy_in_sole']} odo=({o['odometry']['x']:.3f},{o['odometry']['y']:.3f},{o['odometry']['yaw']:.3f}) acc={np.round(o['imu']['accel'],2)}")
q = o['joint_pos']
for j in body[:12]:
    print(j, round(q[j]-q0[j],4), round(o['joint_vel'][j],4), round(o['joint_torque'][j],2))

