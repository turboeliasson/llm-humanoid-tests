from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
body.settle()
print("Settled", body.status())
eyes.look_at([0.,1.30,.88])
state=body.status()
o=state["odometry"]
if state["holding"].get("right") and np.hypot(o["x"],1.30-o["y"])>0.68:
    print("Adjustment",body.walk_to(-.195,.73,yaw=1.32))
    body.settle()
eyes.look_at([0.,1.30,.88])
s=eyes.snap()
robot.show(s["rgb"],"Current bin view")
state=body.status()
print(state)
o=state['odometry']
print("Bin vector in forward,left",np.array([[np.cos(o["yaw"]),np.sin(o["yaw"])],[-np.sin(o["yaw"]),np.cos(o["yaw"])]])@[-o["x"],1.3-o["y"]])
print("Right fingertips",kin.point("right_thumb_tip"),kin.point("right_middle_tip"))
print("Cube",eyes.find_cube(s))
