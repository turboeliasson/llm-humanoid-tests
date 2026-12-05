from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
print(body.status())
eyes.look(yaw=0.0, pitch=0.75)
body.wait(0.5)
s = eyes.snap()
robot.show(s["rgb"], "table_view")
c = eyes.find_cube(s)
print("cube:", c)
print("pelvis:", kin.pelvis_pose())
print("right palm:", kin.point("right_palm"))

