from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
eyes.look_at([0.398,-0.169,1.025])
body.settle()
s=eyes.snap()
cube=eyes.find_cube(s)
print("before",body.status(),cube)
h=hand["right"]
if cube is not None:
    target=np.array(cube['center'])
    target[2]=cube['top_z']-0.024
    st=body.status()
    if st['upright'] and st['odometry']['x']<=-0.05 and abs(cube['surface_z']-1.0)<0.01:
        result=h.pick(target,yaw=0.0,width=0.050,lift=0.14,surface_z=1.0)
        print('pick',result)
        print('after',body.status())
        print("hand",kin.point("right_hand_c"))
        if result.get("ok"):
            print("carry",h.carry())
            print("in carry",body.status(),kin.point('right_hand_c'))
robot.show(eyes.snap()['rgb'],'View after reaching')
