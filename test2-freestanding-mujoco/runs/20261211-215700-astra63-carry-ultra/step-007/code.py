from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0,pitch=0.35)
print(body.walk_to(-0.095,0.026,0.05))
body.settle()
print(body.status())
print(eyes.find_cube(eyes.snap()))
