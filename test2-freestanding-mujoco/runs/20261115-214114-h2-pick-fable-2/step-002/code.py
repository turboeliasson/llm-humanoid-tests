from h2 import body, hand, eyes, kin, robot, jev
body.start()
r = body.walk_to(-0.06, 0.0, yaw=0.0)
print(r)
body.settle()
print(body.status())
eyes.look(pitch=0.75)
body.wait(0.5)
s = eyes.snap()
robot.show(s["rgb"], "view2")
print(eyes.find_cube(s))

