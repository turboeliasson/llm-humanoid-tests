from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
eyes.look(pitch=0.75)
body.wait(0.5)
s = eyes.snap()
robot.show(s["rgb"], "table")
c = eyes.find_cube(s)
print(c)

