from robot_sdk import robot
import json, numpy as np
o = robot.observe()
print("time", o['time'])
print("imu", {k:(np.round(v,4).tolist() if hasattr(v,'__len__') else round(v,4)) for k,v in o['imu'].items()})
print("foot", o['foot'])
print("odom", o['odometry'])
print("N joints", len(robot.JOINTS))
for j in robot.JOINTS:
    if 'lh_' in j or 'rh_' in j: continue
    print(j, round(o['joint_pos'][j],4), round(o['joint_vel'][j],4), round(o['joint_torque'][j],3), robot.limits[j], robot.max_torque[j], robot.default_kp[j], robot.default_kd[j])
m = robot.model
print(m.keys())
print("total mass", m['total_mass_kg'])
print("camera", m['camera'])
print("points", list(m['points'].keys()))

