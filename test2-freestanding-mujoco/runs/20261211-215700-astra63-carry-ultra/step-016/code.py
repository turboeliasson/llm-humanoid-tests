from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0.,pitch=.29)
body.rest_arms()
print("start",body.status())
print("walk",body.walk_to(-.61,-.06))
print("end",body.status())
robot.show(eyes.snap()['rgb'],'View after straight walk')
