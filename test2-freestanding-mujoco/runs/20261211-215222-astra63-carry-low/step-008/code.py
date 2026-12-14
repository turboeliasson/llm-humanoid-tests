from h2 import body,hand,eyes,kin,robot,jev
body.start()
print(body.walk_to(-.12,.745,1.55))
print(body.status())
eyes.look_at([0,1.3,.9])
robot.show(eyes.snap()['rgb'],'approach')
