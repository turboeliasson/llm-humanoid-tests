from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
body.settle()
st=body.status()
print(st)
o=st['odometry']
print('rim clearance',np.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.30)-.2)))
print('hand',kin.point('right_hand_c'))
s=eyes.snap()
robot.show(s['rgb'],'Settled stance at bin')
