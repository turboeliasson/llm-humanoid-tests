from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2
body.start()
body.settle()
print(body.status()["odometry"])
eyes.look(pitch=0.75); body.wait(0.4)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube:", c)
rgb = np.asarray(s["rgb"]).astype(int); P = np.asarray(s["points"])
print(rgb.shape, P.shape)
m = (rgb[...,0]>180)&(rgb[...,1]>80)&(rgb[...,1]<190)&(rgb[...,2]<90)
pts = P[m]
top = pts[np.abs(pts[:,2]-c["top_z"])<0.006]
print("n mask", m.sum(), "n top", len(top))
rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
print("minAreaRect:", rect)
box = cv2.boxPoints(rect); print(box)
# PCA-free edge angle
e = box[1]-box[0]; print("edge angle deg:", np.degrees(np.arctan2(e[1],e[0])))
