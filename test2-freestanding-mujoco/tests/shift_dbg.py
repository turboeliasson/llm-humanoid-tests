import numpy as np
from h2 import body, kin, robot, leg_joints
body.start(fresh=True)
body.wait(3.0)
def cb(b):
    cb.i += 1
    if cb.i % 12 == 0:
        o = b.obs; R = leg_joints("right")
        print(cb.i, "tgt_y", round(float(b.com_target[1]),4), "com_y", round(float(kin.com()[1]),4), "pdes_y", round(float(b.pelvis_des[1]),4), "pel_y", round(float(kin.pelvis_pose()[0][1]),4),
              "roll", round(o["imu"]["roll"],4), "F", o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"], "copR", o["foot"]["right"]["cop_xy_in_sole"],
              "R hiproll/ankroll err", round(b.target[R[1]]-o["joint_pos"][R[1]],3), round(b.target[R[5]]-o["joint_pos"][R[5]],3), "tau", round(o["joint_torque"][R[1]],1), round(o["joint_torque"][R[5]],1))
cb.i = 0
body.on_tick.append(cb)
print("single support point right", body._single_support_point("right").round(4), "right sole", body.feet["right"][0].round(4))
body.shift("right", duration=3.0, settle=2.0)
print(body.status())
