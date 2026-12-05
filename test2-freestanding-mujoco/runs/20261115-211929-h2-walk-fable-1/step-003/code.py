from h2 import body, hand, eyes, kin, robot, jev
body.start()
r = body.walk_to(-0.10, 0.0, yaw=0.0)
print("leg 2:", r)
body.settle()
print("after leg 2:", body.status())

