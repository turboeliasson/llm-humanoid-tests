from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
body.settle(); body.wait(2.0)
print("status", body.status())
print("odom", body.obs["odometry"])
for s in ["left_sole","right_sole"]:
    p = kin.point(s); R = kin.frame(s)
    print(s, np.round(p,3), "yaw", round(float(np.arctan2(R[1,0],R[0,0])),3))
pp, PR = kin.pelvis_pose()
print("pelvis", np.round(pp,3), "yaw", round(float(np.arctan2(PR[1,0],PR[0,0])),3))
print("com", np.round(kin.com(),3))

