from h2 import body, hand, eyes, kin, robot
robot.reset()
body.start(fresh=True)
body.settle()
st = body.status()
print("status", st)
print("odom", body.obs["odometry"])
print("TASK_FAILED: the cube was never delivered to the bin. The bin is 1.1 m to the left, beyond any arm reach from a standing pose, so at least 0.4-0.8 m of stepping is required. Carrying the cube while stepping lost the pinch grip twice, and every stepping attempt in the later runs (built-in walk, my own small and large side-steps, a single wide step) fell within 1-4 steps, usually right after a foot landed. The robot has been reset to standing at the start pose; the cube is back on the table.")

