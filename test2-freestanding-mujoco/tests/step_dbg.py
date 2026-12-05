import numpy as np
from h2 import body, kin, robot, leg_joints
body.start(fresh=True)
body.wait(2.0)
def cb(b):
    cb.i += 1
    if cb.on and cb.i % 8 == 0:
        o = b.obs; R = leg_joints("right")
        e = b.com_target - kin.com()[:2]
        print(cb.i, "err", (e*1000).round(1), "roll", round(o["imu"]["roll"],4), "pitch", round(o["imu"]["pitch"],4), "F", o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"], "copR", o["foot"]["right"]["cop_xy_in_sole"],
              "Lsole z", round(float(kin.point("left_sole")[2]),4), "feetL", b.feet["left"][0].round(3).tolist(), "swing", b.swing,
              "R err hr/ar", round(b.target[R[1]]-o["joint_pos"][R[1]],3), round(b.target[R[5]]-o["joint_pos"][R[5]],3), "tau hr/ar", round(o["joint_torque"][R[1]],1), round(o["joint_torque"][R[5]],1))
cb.i = 0; cb.on = False
body.on_tick.append(cb)
s = body.shift("right"); print("shifted", s["com_error_mm"], s["left_load_share"])
cb.on = True
r = body.step("left", dx=0.08)
print({k: v for k, v in r.items() if k != "status"})
