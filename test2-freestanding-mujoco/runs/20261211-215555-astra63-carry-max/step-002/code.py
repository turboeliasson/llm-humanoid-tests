from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand["right"]
c=eyes.find_cube(eyes.snap())
if c is not None:
    p=[float(c["center"][0]),float(c["center"][1]),float(c["top_z"])-0.024]
    print("Target",p)
    result=h.pick(p,yaw=0.0,width=0.05,lift=0.14,surface_z=float(c["surface_z"]))
    print("Pick",result)
    print("After lift",body.status(),kin.point("right_hand_c"))
    if result.get("ok"):
        print("Carry",h.carry())
        print("Carrying pose",body.status(),kin.point("right_hand_c"))
else:
    print("Cube no longer visible")
robot.show(eyes.snap()["rgb"],"View after grasp attempt")
