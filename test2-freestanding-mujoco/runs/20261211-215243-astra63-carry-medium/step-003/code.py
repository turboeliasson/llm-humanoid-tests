from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0,pitch=.36)
print(body.walk_to(-.17,.70,1.57))
print(body.status())
eyes.look_at([0,1.3,.85])
robot.show(eyes.snap()['rgb'],'bin approach')
print(body.status())
