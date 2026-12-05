from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
def odo():
    o = body.status()["odometry"]; return o["x"], o["y"], o["yaw"]
tx, ty, tyaw = -0.08, -0.03, 0.0
for i in range(8):
    x, y, yaw = odo()
    dx, dy = tx-x, ty-y
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = c*dx + s*dy; left = -s*dx + c*dy
    dyaw = (tyaw-yaw+math.pi)%(2*math.pi)-math.pi
    if math.hypot(dx,dy) < 0.05 and abs(dyaw) < 0.08:
        print("arrived"); break
    # clamp step
    fwd = max(-0.2, min(0.2, fwd)); left = max(-0.2, min(0.2, left)); dyaw = max(-0.3, min(0.3, dyaw))
    r = body.walk(fwd, left, dyaw)
    body.settle()
    x2, y2, yaw2 = odo()
    ddx, ddy = x2-x, y2-y
    print(f"{i}: at ({x:.3f},{y:.3f},{yaw:.3f}) cmd f={fwd:.3f} l={left:.3f} t={dyaw:.3f} -> got f={c*ddx+s*ddy:.3f} l={-s*ddx+c*ddy:.3f} t={yaw2-yaw:.3f} ok={r.get('ok')} stopped={r.get('stopped_by')}")
print(odo())

