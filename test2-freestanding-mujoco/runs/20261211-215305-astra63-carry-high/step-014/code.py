from h2 import body, hand, eyes, kin, robot, jev
body.start()
body.rest_arms()
eyes.look_at([0.,1.3,.82])
body.settle()
s=eyes.snap()
print(body.status())
print(eyes.find_cube(s))
robot.show(s['rgb'],'Unobstructed bin after release')
