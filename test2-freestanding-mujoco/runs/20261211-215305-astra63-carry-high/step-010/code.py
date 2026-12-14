from h2 import body, hand, eyes, kin, robot, jev
body.start()
r=body.walk_to(-.43,1.94)
print(r)
print(body.status())
robot.show(eyes.snap()['rgb'],'Path to bin')
