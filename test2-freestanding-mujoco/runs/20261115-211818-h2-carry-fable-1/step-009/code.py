from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
body.settle()
print(body.status())
for i, p in enumerate([0.75, 1.1]):
    eyes.look(yaw=0.0, pitch=p); body.wait(0.5)
    s = eyes.snap()
    robot.show(s["rgb"], f"look_{p}")
    print("pitch", p, "cube:", eyes.find_cube(s))
eyes.look(yaw=-0.4, pitch=1.1); body.wait(0.5)
s = eyes.snap(); robot.show(s["rgb"], "look_right_down")
print("right-down cube:", eyes.find_cube(s))
