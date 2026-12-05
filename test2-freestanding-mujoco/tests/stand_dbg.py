import numpy as np
from h2 import body, kin, robot, leg_joints
body.start(fresh=True)
L = leg_joints("left")
for i in range(400):
    o = body.tick()
    if i % 25 == 0:
        print(i, "pitch", round(o["imu"]["pitch"],4), "gy", round(o["imu"]["gyro"][1],3), "com_x", round(float(kin.com()[0]),4), "pdes_x", round(float(body.pelvis_des[0]),4), "pel_x", round(float(kin.pelvis_pose()[0][0]),4),
              "odo_x", o["odometry"]["x"], "cop", o["foot"]["left"]["cop_xy_in_sole"],
              "tgt-meas", [round(body.target[n]-o["joint_pos"][n],3) for n in L], "tau", [round(o["joint_torque"][n],1) for n in L])
