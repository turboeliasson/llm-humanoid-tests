from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(pitch=0.75); body.wait(0.3)
c = eyes.find_cube()
print(c)
ctr = [float(c["center"][0]), float(c["center"][1]), float(c["top_z"]) - 0.024]
h = hand["right"]
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.12, surface_z=float(c["surface_z"]))
print("pick", r)
print(body.status())
s = eyes.snap(); robot.show(s["rgb"], "after_pick")

