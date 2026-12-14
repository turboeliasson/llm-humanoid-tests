from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look_at([0,1.30,0.90])
if body.status()["holding"].get("right"):
    w=body.walk_to(-0.19,0.68,yaw=1.56)
    print("Walk",w)
    if w.get("ok"):
        body.settle()
        eyes.look_at([0,1.30,.87])
print("Status",body.status())
print("Right hand",kin.point("right_hand_c"),kin.point("right_thumb_tip"),kin.point("right_middle_tip"))
s=eyes.snap()
robot.show(s["rgb"],"Carrying toward the blue bin")
print("Orange",eyes.find_cube(s))
