from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=.42,pitch=.28)
print(body.status())
print('turn',body.turn_to(.08))
print("after",body.status(),kin.point("right_hand_c"),kin.point("left_hand_c"))
robot.show(eyes.snap()['rgb'],'Open side of the bin')
