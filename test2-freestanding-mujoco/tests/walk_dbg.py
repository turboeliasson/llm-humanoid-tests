import numpy as np
from h2 import body, kin, robot, leg_joints
body.start(fresh=True)
body.wait(2.0)
def cb(b):
    cb.i += 1
    if cb.on and cb.i % 5 == 0 and b.swing:
        o = b.obs; R = leg_joints("right"); L = leg_joints("left")
        e = b.com_target - kin.com()[:2]
        print(cb.i, "sup", b.support, "sw", b.swing, "err", (e*1000).round(1), "roll", round(o["imu"]["roll"],3), "pitch", round(o["imu"]["pitch"],3), "F", o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"],
              "copL", o["foot"]["left"]["cop_xy_in_sole"], "copR", o["foot"]["right"]["cop_xy_in_sole"], "pel", kin.pelvis_pose()[0].round(3).tolist(),
              "pstar-tgt", ((b.dbg["pstar"]-b.com_target)*1000).round(1), "comv", (b.com_v*1000).round(1), "ffR", [round(b.dbg["tau"][n],1) for n in R], "pdR", [round(o["joint_torque"][n],1) for n in R], "Rerr", [round(b.target[n]-o["joint_pos"][n],3) for n in R])
cb.i = 0; cb.on = False
body.on_tick.append(cb)
r = body.step("right", dx=0.10); print("step1", {k: v for k, v in r.items() if k != "status"}, r["status"]["com_error_mm"], r["status"]["left_load_share"])
print("feet", {s: (body.feet[s][0].round(3).tolist(), round(body.feet[s][1],3)) for s in body.feet})
cb.on = True
r = body.step("left", dx=0.20); print("step2", {k: v for k, v in r.items() if k != "status"})
