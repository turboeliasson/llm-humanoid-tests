from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
eyes.look(yaw=0.0,pitch=0.5)
print("Step",body.walk_to(-0.068,-0.022,0.14))
if body.status()["upright"]:
    body.settle()
    eyes.look_at([0.397,-0.171,1.025])
    s=eyes.snap()
    st=body.status()
    o=st['odometry']
    a=o['yaw']
    c=eyes.find_cube(s)
    print("After step",st,c)
    if c:
        print("Body frame", np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@(c["center"][:2]-[o["x"],o["y"]]))
    robot.show(s["rgb"],"New approach")
