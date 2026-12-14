from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
eyes.look(yaw=0., pitch=.34)
print('move',body.walk_to(-.175,.69,yaw=1.52))
st=body.status()
print('after',st)
if st['upright']:
    eyes.look_at([0.,1.3,.86])
    print('pose',body.status(),kin.point('right_hand_c'))
    s=eyes.snap()
    robot.show(s['rgb'],'Bin from adjusted stance')
