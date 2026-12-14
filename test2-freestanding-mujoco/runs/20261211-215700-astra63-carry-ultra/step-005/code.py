from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("before",body.status())
print(body.walk_to(-0.080,-0.043,0.20))
body.settle()
print("after",body.status())
print('cube',eyes.find_cube(eyes.snap()))
