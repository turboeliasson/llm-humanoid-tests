from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.walk_to(-.065,-.085,0.08))
body.settle()
print(body.status())
print(eyes.find_cube(eyes.snap()))
