import numpy as np
from robot_sdk import robot
robot.locomotion(0, 0, 0)
def avg(n=25):
    xs = []
    for i in range(n):
        o = robot.step(); xs.append([o["odometry"]["x"], o["odometry"]["y"], o["odometry"]["yaw"]])
    return np.mean(xs, axis=0), o
for k in range(12):
    m, o = avg(50)
    print("stand", k, m.round(4), "tilt", round(o["imu"]["roll"], 3), round(o["imu"]["pitch"], 3), "F", o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"])
robot.move_joints({"right_shoulder_pitch_joint": -1.0, "right_elbow_joint": 0.4}, 2.5)
for k in range(5):
    m, o = avg(50); print("arm out", k, m.round(4), "tilt", round(o["imu"]["roll"], 3), round(o["imu"]["pitch"], 3), "F", o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"])
robot.locomotion(0.3, 0, 0); avg(100); robot.locomotion(0, 0, 0)
for k in range(6):
    m, o = avg(50); print("after walk", k, m.round(4), "tilt", round(o["imu"]["roll"], 3), round(o["imu"]["pitch"], 3), "gyro", o["imu"]["gyro"])
