from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
r=body.walk_to(-0.19,0.70,yaw=1.55)
print(r)
if 'stopped_by' not in r and body.status()['upright']:
    eyes.look_at([0,1.3,.87])
    body.settle()
    o=body.status()['odometry']
    print('distance to edge',math.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.30)-.2)))
    print('distance to table',math.hypot(max(0,.3-o['x']),max(0,abs(o['y'])-.45)))
    robot.show(eyes.snap()['rgb'],'Updated stance')
print(body.status())
