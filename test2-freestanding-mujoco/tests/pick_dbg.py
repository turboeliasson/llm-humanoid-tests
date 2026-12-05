import numpy as np
from h2 import body, hand, eyes, kin, robot, arm_joints
body.start(fresh=True)
body.wait(2.0)
eyes.look(pitch=0.75)
c = eyes.find_cube()
h = hand["right"]
ctr = np.array([c["center"][0], c["center"][1], c["top_z"] - 0.018])
h.tuck(0.5)
def report(tag, cc, w):
    tt = h.pinch_targets(cc, 0.0, w)
    o = body.obs
    print(tag, {f: ((kin.point(f"right_{f}_tip") - p) * 1000).round(1).tolist() for f, p in tt.items()},
          "arm err", [round(body.target[n] - o["joint_pos"][n], 3) for n in arm_joints("right")], "touch", o["touch"]["right"],
          "fin err", {n.split("right_")[1]: round(body.target[n] - o["joint_pos"][n], 2) for n in h.pinch_shape(w) if abs(body.target[n] - o["joint_pos"][n]) > 0.05})
for z in (0.10, 0.05, 0.02, 0.0):
    r = h.pinch_at(ctr + [0, 0, z], 0.0, 0.074, duration=2.0)
    print("z", z, r); report("   ", ctr + [0, 0, z], 0.074)
robot.show(eyes.snap()["rgb"], "at_grasp")
