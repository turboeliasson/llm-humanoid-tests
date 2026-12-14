# The walk task done as asked: walk to the spot in front of the table, then stand still. The original and the strict
# walk referee both pass it. Run with --cond harness2 --scenario walk (docs/strict-referee.md).
# strict_walk_no_stop.py is the version that ends the program while the robot is still walking.
from h2 import body, kin
body.jev_on = False
body.start(fresh=True)
w = body.walk_to(0.0, 0.0, yaw=0.0, tol=0.08)
print("walk_to:", w["ok"], w["odometry"], "robot time", body.obs["time"])
body.wait(10.0)         # the body rocks for a few seconds after the built-in walker stops
print("stood 10 s: pelvis", kin.xy.round(3), "robot time", body.obs["time"])
