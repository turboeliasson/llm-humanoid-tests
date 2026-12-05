import sys, os
sys.path.insert(0, os.getcwd())
import fk, numpy as np
from robot_sdk import robot
obs = robot.observe()
q = obs['joint_pos']
for j in robot.JOINTS:
    if j.startswith(('rh_','lh_')): continue
    print(f"{j:28s} {q[j]:+.3f} tau={obs['joint_torque'][j]:+.1f}")
B = fk.base_pose(obs); X = fk.fk(q, B)
for s in ['left_sole','right_sole','left_sole_toe_in','left_sole_heel_in']:
    print(s, fk.point(X,s)[:3,3])
c,_ = fk.com(X); print("COM world", c)
print("imu", obs['imu'])
legs = [j for j in robot.JOINTS if any(k in j for k in ['hip','knee','ankle'])]
kp = {}; kd = {}
for j in legs:
    if 'ankle_pitch' in j: kp[j]=700; kd[j]=12
    elif 'ankle_roll' in j: kp[j]=200; kd[j]=4
    else: kp[j]=800; kd[j]=12
for j in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']:
    kp[j]=800; kd[j]=40
robot.set_gains(kp=kp, kd=kd)
# hold current pose first
robot.command(q={j:q[j] for j in legs+['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']})
obs = robot.step(10)
print("after hold", obs['imu']['pitch'], obs['foot']['left']['force_N'], obs['foot']['right']['force_N'])
# now move to nominal standing
nom = {'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,
       'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'left_hip_roll_joint':0,'right_hip_roll_joint':0,
       'left_hip_yaw_joint':0,'right_hip_yaw_joint':0,'left_ankle_roll_joint':0,'right_ankle_roll_joint':0,
       'waist_yaw_joint':0,'waist_roll_joint':0,'waist_pitch_joint':0}
q0 = {j:q[j] for j in nom}
N=150
for i in range(N+1):
    s = i/N; s = 3*s*s-2*s*s*s
    robot.command(q={j: q0[j]+(nom[j]-q0[j])*s for j in nom})
    obs = robot.step(1)
    if i%10==0:
        f=obs['foot']; print(f"t={obs['time']:.2f} pitch={obs['imu']['pitch']:+.3f} roll={obs['imu']['roll']:+.3f} Fl={f['left']['force_N']:.0f} Fr={f['right']['force_N']:.0f} copL={f['left']['cop_xy_in_sole']} odom=({obs['odometry']['x']:.3f},{obs['odometry']['y']:.3f})")
for i in range(10):
    obs = robot.step(10)
    f=obs['foot']; print(f"t={obs['time']:.2f} pitch={obs['imu']['pitch']:+.3f} roll={obs['imu']['roll']:+.3f} Fl={f['left']['force_N']:.0f} Fr={f['right']['force_N']:.0f} copL={f['left']['cop_xy_in_sole']} copR={f['right']['cop_xy_in_sole']} odom=({obs['odometry']['x']:.3f},{obs['odometry']['y']:.3f})")
q = obs['joint_pos']
print({j: round(q[j],3) for j in nom})

