from h2 import body, hand, eyes, kin, robot
import numpy as np, math
robot.reset()
body.start(fresh=True)
body.settle()
print("status", body.status())
print("odom", body.obs["odometry"])
for sd in ["left","right"]:
    q = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
    print(sd, np.round(q,3), round(math.atan2(R[1,0],R[0,0]),3))
eyes.look(yaw=0.0, pitch=0.75)
body.wait(1.0)
s = eyes.snap()
print("cube", eyes.find_cube(s))

