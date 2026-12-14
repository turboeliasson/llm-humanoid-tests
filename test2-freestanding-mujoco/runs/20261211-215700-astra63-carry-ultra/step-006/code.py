from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.walk_to(-0.09,0.012,0.0))
body.settle()
print(body.status())
s=eyes.snap()
print('cube',eyes.find_cube(s))
robot.show(s['rgb'],'Alignment with the cube')
