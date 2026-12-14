from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
s=eyes.snap()
c=eyes.find_cube(s)
h=hand['right']
p=body.status()
print("start",p,c)
if c is not None and abs(c['surface_z']-1)<.007 and p['upright'] and p['odometry']['x']<=-.05:
    target=np.array(c['center'])
    target[2]=c['top_z']-.024
    res=h.pick(target,yaw=0.,width=.05,lift=.135,surface_z=1.)
    print('pick',res)
    print('after pick',body.status(),'centre',kin.point("right_hand_c"))
    if res.get("ok"):
        print("carry",h.carry())
        print("carrying",body.status(),kin.point('right_hand_c'))
print({k:v for k,v in body.target.items() if 'waist' in k or 'head' in k})
for f in ['thumb','index','middle','ring','pinky']: print(f,kin.point('right_'+f+'_tip'))
robot.show(eyes.snap()['rgb'],'Right hand and cube')
