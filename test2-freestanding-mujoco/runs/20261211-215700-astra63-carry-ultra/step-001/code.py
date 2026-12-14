from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
s=eyes.snap()
print('cube', eyes.find_cube(s))
robot.show(s['rgb'],'Starting view')
