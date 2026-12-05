import os, sys
sys.path.insert(0, os.getcwd())
from robot_sdk import robot
import numpy as np
o = robot.observe()
legs = [s+j for s in ['left_','right_'] for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint','ankle_pitch_joint','ankle_roll_joint']]
print({j: round(o['joint_pos'][j],3) for j in legs})
print({j: round(o['joint_torque'][j],1) for j in legs})
print('waist', {j: round(o['joint_pos'][j],3) for j in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']})
kp = {}; kd = {}
for s in ['left_','right_']:
    for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint']:
        kp[s+j]=1000; kd[s+j]=25
    kp[s+'ankle_pitch_joint']=500; kd[s+'ankle_pitch_joint']=10
    kp[s+'ankle_roll_joint']=300; kd[s+'ankle_roll_joint']=6
for j in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']:
    kp[j]=1500; kd[j]=50
robot.set_gains(kp=kp, kd=kd)
nom = {}
for s in ['left_','right_']:
    nom[s+'hip_pitch_joint']=-0.25; nom[s+'knee_joint']=0.5; nom[s+'ankle_pitch_joint']=-0.25
    nom[s+'hip_roll_joint']=0; nom[s+'hip_yaw_joint']=0; nom[s+'ankle_roll_joint']=0
for j in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']: nom[j]=0
robot.command(q=nom)
for i in range(20):
    o = robot.step(5)
    print(round(o['time'],2), o['foot']['left']['force_N'], o['foot']['right']['force_N'], 'r', round(o['imu']['roll'],4), 'p', round(o['imu']['pitch'],4), o['foot']['left']['cop_xy_in_sole'], o['foot']['right']['cop_xy_in_sole'], o['odometry'], 'gy', np.round(o['imu']['gyro'],3))
print({j: round(o['joint_pos'][j],3) for j in legs})
print({j: round(o['joint_torque'][j],1) for j in legs})

