from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.turn_to(0.155))
eyes.look_at([.398,-.168,1.025])
body.settle()
s=eyes.snap()
print(body.status())
print(eyes.find_cube(s))
robot.show(s['rgb'],"Cube relative to the right arm")
