from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
eyes.look(yaw=0.0,pitch=0.75)
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Table and initial stance')
