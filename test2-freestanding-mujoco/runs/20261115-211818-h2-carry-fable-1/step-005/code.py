from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2
body.start()
body.settle()
print(body.status()["odometry"])
eyes.look(pitch=0.75); body.wait(0.4)
s = eyes.snap()
c = eyes.find_cube(s)
rgb = np.asarray(s["rgb"]).astype(int); P = np.asarray(s["points"])
m = (rgb[...,0]>180)&(rgb[...,1]>80)&(rgb[...,1]<190)&(rgb[...,2]<90)
pts = P[m]; top = pts[np.abs(pts[:,2]-c["top_z"])<0.006]
rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
box = cv2.boxPoints(rect); e = box[1]-box[0]
ang = np.arctan2(e[1],e[0])
yaw = (ang + np.pi/4) % (np.pi/2) - np.pi/4   # face normal nearest to +x
print("rect", rect, "grasp yaw", yaw)
ctr = [float(rect[0][0]), float(rect[0][1]), float(c["top_z"]) - 0.024]
print("center", ctr)
h = hand["right"]
r = h.pick(ctr, yaw=float(yaw), width=0.06, lift=0.12)
print("pick:", r)
print("touch:", h.touch())
print("tips:", kin.point("right_thumb_tip"), kin.point("right_index_tip"))
s2 = eyes.snap()
robot.show(s2["rgb"], "after_pick")
print("cube now:", eyes.find_cube(s2))
print(body.status())
