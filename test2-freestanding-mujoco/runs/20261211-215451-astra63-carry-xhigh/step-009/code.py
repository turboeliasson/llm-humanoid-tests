from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
print('walk',body.walk_to(-.615,1.175))
st=body.status()
print(st)
if st['upright']:
    eyes.look_at([0.,1.3,.85])
    s=eyes.snap()
    robot.show(s['rgb'],'Straight approach from the side')
    print('hand',kin.point('right_hand_c'))
    print('stance',body.status())
