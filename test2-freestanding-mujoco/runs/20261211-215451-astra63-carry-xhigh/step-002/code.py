from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
h=hand['right']
eyes.look_at([0.396,-0.175,1.025])
body.settle()
s=eyes.snap()
c=eyes.find_cube(s)
print('before',body.status(),'target',c)
if c is not None and abs(c['surface_z']-1.)<.01:
    target=c['center'].copy()
    target[2]=c['top_z']-.024
    p=h.pick(target,yaw=0.,width=.05,lift=.14,surface_z=max(1.,c['surface_z']))
    print('pick',p)
    print('after',body.status())
    print('hand',kin.point('right_hand_c'))
    s=eyes.snap()
    robot.show(s['rgb'],'Right hand after pick')
    if p['ok']:
        print('carry',h.carry())
        print('carrying pose',body.status(),kin.point('right_hand_c'))
