import numpy as np, math
from robot_sdk import robot
def avg(n=10):
    xs = []
    for i in range(n):
        o = robot.step(); xs.append([o["odometry"]["x"], o["odometry"]["y"], o["odometry"]["yaw"]])
    m = np.mean(xs, axis=0); return m, o
def trial(tag, v, secs=3.0):
    robot.locomotion(0, 0, 0); robot.step(75)
    a, _ = avg()
    robot.locomotion(*v); robot.step(int(secs / 0.02))
    robot.locomotion(0, 0, 0); robot.step(50)
    b, o = avg()
    d = b - a; c, s = math.cos(a[2]), math.sin(a[2])
    fwd, left = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    print(f"{tag:22s} cmd {v} -> forward {fwd:+.2f} m, left {left:+.2f} m, yaw {((d[2]+math.pi)%(2*math.pi)-math.pi):+.2f} rad  (ideal {v[0]*secs:+.2f}, {v[1]*secs:+.2f}, {v[2]*secs:+.2f}) tilt {o['imu']['roll']:+.2f} {o['imu']['pitch']:+.2f}")
def suite(name):
    print("==", name)
    for tag, v in (("forward 0.4", (0.4, 0, 0)), ("forward 0.25", (0.25, 0, 0)), ("back 0.25", (-0.25, 0, 0)), ("left 0.2", (0, 0.2, 0)), ("right 0.2", (0, -0.2, 0)),
                   ("turn left 0.6", (0, 0, 0.6)), ("turn right 0.6", (0, 0, -0.6)), ("turn left 0.4", (0, 0, 0.4)), ("turn right 0.4", (0, 0, -0.4))):
        trial(tag, v)
        o = robot.observe()
        if abs(o["imu"]["roll"]) > 0.8 or abs(o["imu"]["pitch"]) > 0.8:
            print("FELL"); robot.reset(); robot.locomotion(0, 0, 0); robot.step(150)
robot.locomotion(0, 0, 0); robot.step(150)
suite("arms at start pose")
robot.move_joints({"right_shoulder_pitch_joint": -0.9, "right_elbow_joint": 0.9, "right_shoulder_roll_joint": -0.1}, 2.0)
suite("right hand held out in front")
robot.move_joints({"right_shoulder_pitch_joint": 0.2, "right_elbow_joint": 1.5, "right_shoulder_roll_joint": -0.15, "left_shoulder_pitch_joint": 0.25, "left_elbow_joint": 0.55}, 2.0)
suite("right forearm folded up close to the body")
