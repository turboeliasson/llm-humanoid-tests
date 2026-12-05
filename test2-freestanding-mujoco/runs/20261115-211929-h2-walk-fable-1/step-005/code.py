from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("before:", body.status()["odometry"])
# back off to the right, away from the table, then re-approach straight on
r = body.walk_to(-0.55, -0.10, yaw=0.0)
print("leg A:", r)
body.settle()
o = body.status()["odometry"]
print("after A:", o)
if r.get("ok") and body.status()["upright"]:
    # the walker has drifted ~0.1 m to the left on each forward leg: aim a little right of centre
    r2 = body.walk_to(-0.10, -0.08, yaw=0.0)
    print("leg B:", r2)
    body.settle()
    print("after B:", body.status())

