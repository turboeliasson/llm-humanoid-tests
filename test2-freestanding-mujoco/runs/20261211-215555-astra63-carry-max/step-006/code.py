from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand["right"]
eyes.look_at([0,1.3,.90])
if body.status()["holding"].get("right"):
    result=h.place_in_box([0.,1.30],half=0.12,top_z=0.90)
    print("Placement",result)
    if result.get("ok"):
        body.wait(.9)
print("Current",body.status())
print("Hand",kin.point("right_hand_c"),"Tips",kin.point("right_thumb_tip"),kin.point("right_middle_tip"))
s=eyes.snap()
robot.show(s["rgb"],"View of hand and bin after placement step")
print("Orange",eyes.find_cube(s))
