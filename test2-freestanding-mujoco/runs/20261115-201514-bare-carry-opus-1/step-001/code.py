from robot_sdk import robot
import json
o = robot.observe()
print("time", o['time'])
print("imu", o['imu'])
print("foot", o['foot'])
print("odom", o['odometry'])
print("touch", o['touch'])
for j in robot.JOINTS:
    print(j, round(o['joint_pos'][j],3), robot.limits[j], robot.max_torque[j], robot.default_kp[j], robot.default_kd[j], round(o['joint_torque'][j],2))
m = robot.model
print(m.keys())
print("camera", m['camera'])
print("total mass", m['total_mass_kg'])
print("points", list(m['points'].keys()))

