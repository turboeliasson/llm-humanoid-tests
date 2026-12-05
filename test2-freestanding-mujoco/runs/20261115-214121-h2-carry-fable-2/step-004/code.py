from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
r = body.turn_to(0.0); print("turn", r)
body.settle()
o = body.status()["odometry"]; print(o)
# relative step to reach (-0.05, -0.02)
tx, ty = -0.05, -0.02
dx, dy = tx-o["x"], ty-o["y"]
cy, sy = math.cos(o["yaw"]), math.sin(o["yaw"])
fwd = cy*dx + sy*dy; left = -sy*dx + cy*dy
print("rel", fwd, left)
r = body.walk(fwd, left, -o["yaw"]); print("walk", r)
body.settle()
o = body.status()["odometry"]; print(o)
if abs(o["yaw"])>0.12:
    print(body.turn_to(0.0)); body.settle(); print(body.status()["odometry"])
eyes.look(pitch=0.75); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "stance")
print(eyes.find_cube(s))

