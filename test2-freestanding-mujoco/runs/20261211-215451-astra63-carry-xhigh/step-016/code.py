from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
def clearance():
    o=body.status()['odometry']
    return math.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.3)-.2))
print(body.status(),clearance())
if clearance()<.37 and body.status()['upright']:
    print('turn',body.turn_to(-.87))
    print('stance',body.status(),clearance())
if body.status()['upright']:
    eyes.look_at([-.086,1.294,.825])
    body.settle()
    print('settled',body.status(),clearance())
    print('hands',kin.point('left_hand_c'),kin.point('right_hand_c'))
    s=eyes.snap()
    print(eyes.find_cube(s))
    robot.show(s['rgb'],'View from corner of bin')
