from h2 import body,hand,eyes,kin,robot,jev
body.start()
print(body.status())
eyes.look(pitch=.75)
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'table')
