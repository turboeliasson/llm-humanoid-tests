import os, sys
sys.path.insert(0, os.getcwd())
from robot_sdk import robot
import numpy as np
r = robot.reset()
print('reset ->', str(r)[:300])
o = robot.observe()
print('t', o['time'], o['foot'], o['odometry'])
legs = [s+j for s in ['left_','right_'] for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint','ankle_pitch_joint','ankle_roll_joint']]
kp = {}; kd = {}
for s in ['left_','right_']:
    for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint']:
        kp[s+j]=1000; kd[s+j]=25
    kp[s+'ankle_pitch_joint']=500; kd[s+'ankle_pitch_joint']=10
    kp[s+'ankle_roll_joint']=300; kd[s+'ankle_roll_joint']=6
for j in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']:
    kp[j]=1500; kd[j]=50
robot.set_gains(kp=kp, kd=kd)
q0 = {j: o['joint_pos'][j] for j in robot.JOINTS}
robot.command(q=q0)
log=[]
for i in range(150):
    o = robot.step(1)
    if i%10==0 or i<10:
        print(round(o['time'],2), o['foot']['left']['force_N'], o['foot']['right']['force_N'], 'r', round(o['imu']['roll'],4), 'p', round(o['imu']['pitch'],4), o['foot']['left']['cop_xy_in_sole'], o['foot']['right']['cop_xy_in_sole'], o['odometry'])
print({j: round(o['joint_pos'][j],3) for j in legs})
print({j: round(o['joint_torque'][j],1) for j in legs})

