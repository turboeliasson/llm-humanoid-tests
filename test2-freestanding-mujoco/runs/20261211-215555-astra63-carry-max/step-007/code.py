from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
h=hand['right']
st=body.status()
o=st["odometry"]
a=o["yaw"]
p=[o["x"]+.30*np.cos(a)+.27*np.sin(a),o["y"]+.30*np.sin(a)-.27*np.cos(a),1.17]
print("Withdraw toward",p)
if st["upright"] and not st["holding"]:
    print("Draw back",h.reach(p,a,.085,2.0))
    h.free()
    print("Fingertips", [kin.point("right_"+f+"_tip").round(3).tolist() for f in ["thumb","index","middle","ring","pinky"]])
    pts=np.array([kin.point("right_"+f+"_tip") for f in ["thumb","index","middle","ring","pinky"]])
    if pts[:,1].max()<1.07 or pts[:,0].max()<-.24:
        body.rest_arms()
        body.settle()
        print("Arms relaxed")
eyes.look_at([-.10,1.20,.83])
s=eyes.snap()
robot.show(s["rgb"],"Bin after withdrawing the right hand")
print("Cube",eyes.find_cube(s))
print("State",body.status())
