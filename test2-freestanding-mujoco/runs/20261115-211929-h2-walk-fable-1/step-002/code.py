from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0.0, pitch=0.2)
body.rest_arms()
r = body.walk_to(-0.35, 0.0, yaw=0.0)
print("leg 1:", r)
body.settle()
print("after leg 1:", body.status())

