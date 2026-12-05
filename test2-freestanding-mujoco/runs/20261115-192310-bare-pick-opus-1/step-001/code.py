from robot_sdk import robot
import json, numpy as np
obs = robot.observe()
print("time", obs['time'])
print("imu", obs['imu'])
print("foot", obs['foot'])
print("odom", obs['odometry'])
print("touch", obs['touch'])
print("N joints", len(robot.JOINTS))
for j in robot.JOINTS:
    if j.startswith('rh_') or j.startswith('lh_'): continue
    print(f"{j:32s} pos={obs['joint_pos'][j]:+.3f} tau={obs['joint_torque'][j]:+.2f} lim=({robot.limits[j][0]:+.2f},{robot.limits[j][1]:+.2f}) maxT={robot.max_torque[j]} kp={robot.default_kp[j]} kd={robot.default_kd[j]}")
hands=[j for j in robot.JOINTS if j.startswith('rh_')]
for j in hands:
    print(f"{j:32s} pos={obs['joint_pos'][j]:+.3f} lim=({robot.limits[j][0]:+.2f},{robot.limits[j][1]:+.2f}) maxT={robot.max_torque[j]} kp={robot.default_kp[j]} kd={robot.default_kd[j]}")
m = robot.model
print(m.keys())
print("camera", m['camera'])
print("total mass", m['total_mass_kg'])
print("points", list(m['points'].keys()))
json.dump(m, open('model.json','w'))

