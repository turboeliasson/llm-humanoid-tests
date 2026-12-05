extra = r'''

# ---- added: damping and an outward-roll guard -------------------------------------------------------
GUARD = {"on": True, "events": 0, "max_push": 0.0, "active": None}
def tune2(hip_yaw_kd=100.0, leg_kd=80.0):
    kd = {}
    for s in SIDES:
        kd[f"{s}_hip_yaw_joint"] = hip_yaw_kd
        for j in ("hip_pitch", "hip_roll", "knee"):
            kd[f"{s}_{j}_joint"] = leg_kd
    robot.set_gains(kd=kd)

def guard(b):
    """If the body rolls outward over one foot while the other foot is meant to be on the ground, press that foot down."""
    if not GUARD["on"]:
        return
    roll = math.degrees(b.obs["imu"]["roll"])
    fl, fr = b.obs["foot"]["left"]["force_N"], b.obs["foot"]["right"]["force_N"]
    # roll > 0 tips toward the right foot; the left foot then lifts. roll < 0 tips toward the left.
    if roll > 0 and fr > fl:
        free, excess = "left", roll - 1.5
    elif roll < 0 and fl > fr:
        free, excess = "right", -roll - 1.5
    else:
        free, excess = None, -1
    for sd in SIDES:
        if sd == b.swing:
            continue
        p, y = b.feet[sd]
        if sd == free and excess > 0:
            push = 0.23 * math.sin(math.radians(abs(roll))) + 0.004
            push = min(push, 0.03)
            if p[2] > -push:
                b.feet[sd] = (np.array([p[0], p[1], -push]), y)
            GUARD["events"] += 1
            GUARD["max_push"] = max(GUARD["max_push"], push)
            GUARD["active"] = sd
        elif p[2] < 0:
            # release the push slowly once the roll is back
            nz = min(0.0, p[2] + 0.0005)
            b.feet[sd] = (np.array([p[0], p[1], nz]), y)

def install_guard():
    if guard not in body.on_tick:
        body.on_tick.append(guard)
'''
src = open("mystep.py").read()
if "def guard(" not in src:
    open("mystep.py", "w").write(src + extra)
print("mystep.py updated")
from h2 import body, kin, robot
robot.reset()
body.start(fresh=True)
import sys; sys.path.insert(0, ".")
import mystep as ms
ms.tune2(100.0, 80.0)
ms.install_logger()
ms.install_guard()
body.settle(); body.wait(1.0)
print("after reset:", body.status(), body.obs["odometry"], ms.soles())

