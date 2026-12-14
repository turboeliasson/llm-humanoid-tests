from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.walk_to(-0.32,0.78,1.25))
eyes.look_at([0,1.3,.85])
print(body.status())
robot.show(eyes.snap()['rgb'],'bin')
