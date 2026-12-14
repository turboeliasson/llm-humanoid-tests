from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look_at([0.,1.30,.87])
body.settle()
print(body.status())
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Bin and fingers at rest')
