from h2 import body,hand,eyes,kin,robot,jev
body.start()
eyes.look_at([0,1.3,.85])
print(body.walk_to(-.12,.745,1.57))
print(body.status())
robot.show(eyes.snap()['rgb'],'bin')
