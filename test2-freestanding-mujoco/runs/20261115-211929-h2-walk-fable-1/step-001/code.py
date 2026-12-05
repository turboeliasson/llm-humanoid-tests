from h2 import body, hand, eyes, kin, robot, jev
body.start()
st = body.status()
print("status:", st)
eyes.look(yaw=0.0, pitch=0.3)
s = eyes.snap()
robot.show(s["rgb"], "start_view")

