from h2 import body, hand, eyes, kin, robot, jev
body.start()
h = hand["right"]
print("palm:", kin.point("right_palm"), "index tip:", kin.point("right_index_tip"), "thumb tip:", kin.point("right_thumb_tip"))
try:
    h.free()
except Exception as e:
    print("free err", e)
h.open()
body.rest_arms()
body.settle()
print(body.status()["odometry"])
eyes.look(pitch=0.75); body.wait(0.4)
s = eyes.snap()
robot.show(s["rgb"], "after_retract")
print("cube:", eyes.find_cube(s))
