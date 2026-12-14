from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
print('hands',kin.point('left_hand_c'),kin.point('right_hand_c'))
print('initial',body.status())
print('turn',body.turn_to(-.57))
st=body.status()
print('turned',st)
if st['upright']:
    eyes.look_at([-.086,1.294,.825])
    st=body.status()
    print('current',st)
    print('hands',kin.point('left_hand_c'),kin.point('right_hand_c'))
    o=st['odometry']
    print('rim clearance',math.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.3)-.2)))
    s=eyes.snap()
    print(eyes.find_cube(s))
    robot.show(s['rgb'],'Bin and robot after small pivot')
