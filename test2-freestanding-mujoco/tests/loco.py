import numpy as np
from robot_sdk import robot
def run(tag, v, secs, arm=None):
    robot.locomotion(*v)
    for i in range(int(secs / 0.02)):
        if arm:
            s = np.sin(i * 0.02 * 2.0)
            robot.command(q={"right_shoulder_pitch_joint": 0.35 - 0.9 * abs(s), "left_shoulder_pitch_joint": 0.35 - 0.9 * abs(s)})
        o = robot.step()
    print(tag, "odo", o["odometry"], "tilt", round(o["imu"]["roll"], 3), round(o["imu"]["pitch"], 3), "feet", o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"], "t", o["time"])
print(robot.velocity_limits)
run("stand 5s", (0, 0, 0), 5)
run("fwd 0.4 for 3s", (0.4, 0, 0), 3)
run("stop 2s", (0, 0, 0), 2)
run("left 0.2 for 3s", (0, 0.2, 0), 3)
run("turn 0.6 for 2.6s", (0, 0, 0.6), 2.6)
run("stop 2s", (0, 0, 0), 2)
run("stand with arm waving 6s", (0, 0, 0), 6, arm=True)
run("back -0.2 for 2s", (-0.2, 0, 0), 2)
run("stop 3s", (0, 0, 0), 3)
