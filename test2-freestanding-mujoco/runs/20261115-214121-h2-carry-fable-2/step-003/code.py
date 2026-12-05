from h2 import body, hand, eyes, kin, robot, jev
body.start()
hand["right"].free()
body.rest_arms()
body.settle()
print(body.status()["odometry"])
r = body.walk_to(-0.08, 0.0, yaw=0.0)
print("walk", r)
body.settle()
print(body.status()["odometry"])
eyes.look(pitch=0.75); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "back")
print(eyes.find_cube(s))

