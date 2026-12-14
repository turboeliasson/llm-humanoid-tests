from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
body.rest_arms()
body.settle()
st=body.status()
print(st)
o=st['odometry']
print('clearance',math.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.3)-.2)))
print('feet',body.facts())
s=eyes.snap()
print('cube',eyes.find_cube(s))
robot.show(s['rgb'],'Orange cube in blue bin with both arms relaxed')
