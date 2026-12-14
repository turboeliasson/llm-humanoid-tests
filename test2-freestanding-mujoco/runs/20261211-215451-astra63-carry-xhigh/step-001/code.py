from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
eyes.look(yaw=0., pitch=0.75)
s=eyes.snap()
print('cube',eyes.find_cube(s))
print('pose',body.status())
robot.show(s['rgb'],'Initial view of the table')
