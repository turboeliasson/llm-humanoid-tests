from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
body.settle()
eyes.look_at([0.3983,-0.1685,1.025])
s=eyes.snap()
c=eyes.find_cube(s)
st=body.status()
print("Pre-grasp",st,c)
h=hand["right"]
if st['upright'] and c is not None:
    o=st['odometry']
    a=o['yaw']
    p=c['center'].copy()
    p[2]=c['top_z']-0.024
    f,l=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@(p[:2]-[o['x'],o['y']])
    print("Forward and left from pelvis, m",f,l)
    if 0.30<f<0.61 and -0.40<l<0.03 and abs(a)<0.55 and o['x']<=-0.05 and abs(c['surface_z']-1.0)<0.006:
        r=h.pick(p,yaw=0.0,width=0.05,lift=0.12,surface_z=max(1.0,float(c['surface_z'])))
        print("Pick",r)
        print("Post lift",body.status())
        if r.get("ok") and body.status()['upright']:
            print("Carry",h.carry())
        print("Current",body.status())
        print("Grasp centre",kin.point("right_hand_c"))
        robot.show(eyes.snap()['rgb'],"View after right hand movement")
