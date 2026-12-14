from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math
eyes.look(yaw=0., pitch=.28)
st=body.status()
print('before walking',st)
if st['upright'] and st['holding'].get('right') and st['touch']['right']['thumb']>.4:
    print('walk',body.walk_to(-.17,.68,yaw=math.pi/2))
    st=body.status()
    print('arrived',st,'hand',kin.point('right_hand_c'))
    if st['upright']:
        eyes.look_at([0.,1.3,.85])
        s=eyes.snap()
        robot.show(s['rgb'],'Approach to blue bin')
        print('now',body.status(),'hand',kin.point('right_hand_c'))
