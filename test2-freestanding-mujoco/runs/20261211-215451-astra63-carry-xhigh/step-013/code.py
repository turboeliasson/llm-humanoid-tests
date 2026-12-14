from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
h=hand['right']
st=body.status()
print(st)
if st['upright'] and not st['holding'] and max(h.touch().values())<.1:
    o=st['odometry']
    a=o['yaw']
    target=[o['x']+.23*math.cos(a)+.255*math.sin(a),o['y']+.23*math.sin(a)-.255*math.cos(a),1.19]
    print('retract target',target)
    print('withdraw',h.reach(target,a,.078,1.9))
    h.free()
    print('post',body.status(),kin.point('right_hand_c'))
    print('finger positions',[kin.point('right_'+f+'_tip') for f in ('thumb','index','middle','ring','pinky')])
    s=eyes.snap()
    robot.show(s['rgb'],'View as the open hand clears the bin')
    print(eyes.find_cube(s))
