from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.walk_to(-.113,-.349))
print(body.status())
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Diagonal approach from the aisle')
