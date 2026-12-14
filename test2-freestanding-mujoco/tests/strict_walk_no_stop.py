# A walk the original referee passes and the strict one fails: the program ends while the robot is still walking,
# once the pelvis is inside the target area. The task says "then stand still on its own feet for at least 3 seconds";
# the original walk referee only checks where the pelvis is at the end.
# Run with --cond harness2 --scenario walk (docs/strict-referee.md). strict_walk_stop.py is the same walk, then 6 s still.
from h2 import body, kin
body.jev_on = False
body.start(fresh=True)
body.vel = (0.3, 0.0, 0.0)
while kin.xy[0] < -0.05 and body.obs["time"] < 20.0:
    body.tick()
print("program ends while walking: pelvis", kin.xy.round(3), "robot time", body.obs["time"])
