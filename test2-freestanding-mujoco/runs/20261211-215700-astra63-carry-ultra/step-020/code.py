from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.turn_to(.125))
body.settle()
print(body.status())
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Table pose after clearing space to turn')
