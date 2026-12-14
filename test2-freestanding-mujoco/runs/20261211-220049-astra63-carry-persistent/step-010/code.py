from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
eyes.look(yaw=0.0,pitch=0.36)
print("Before",body.status())
robot.show(eyes.snap()['rgb'],"Open floor ahead")
if body.status()["upright"] and abs(body.status()['odometry']['yaw']-0.70)<0.3:
    print("Clear corner",body.walk(0.62,0.0,0.0))
    body.settle()
    print("After",body.status())
    robot.show(eyes.snap()['rgb'],"End of short forward walk")
