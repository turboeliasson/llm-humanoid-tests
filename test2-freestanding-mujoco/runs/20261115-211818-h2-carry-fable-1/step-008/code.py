from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2
body.start()
h = hand["right"]
h.free(); h.open()
body.rest_arms()
body.settle()
print("odo before", body.status()["odometry"])
w = body.walk(0.0, -0.08, 0.0)
print("walk:", w)
body.settle()
o = body.status()["odometry"]; print("odo after", o)
if o["x"] > -0.06:
    w = body.walk(-(o["x"] + 0.10), 0.0, 0.0); print("back off:", w); body.settle()
    o = body.status()["odometry"]; print("odo", o)
eyes.look(pitch=0.75); body.wait(0.4)

def measure():
    s = eyes.snap()
    c = eyes.find_cube(s)
    if c is None: return None, s
    rgb = np.asarray(s["rgb"]).astype(int); P = np.asarray(s["points"])
    m = (rgb[...,0]>150)&(rgb[...,1]>60)&(rgb[...,1]<190)&(rgb[...,2]<90)
    pts = P[m]; top = pts[np.abs(pts[:,2]-c["top_z"])<0.006]
    rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
    box = cv2.boxPoints(rect); e = box[1]-box[0]
    ang = np.arctan2(e[1],e[0])
    yaw = float((ang + np.pi/4) % (np.pi/2) - np.pi/4)
    return {"xy": [float(rect[0][0]), float(rect[0][1])], "size": rect[1], "yaw": yaw, "top_z": float(c["top_z"])}, s

mres, s = measure()
print("measure:", mres)
robot.show(s["rgb"], "before")
yaw = mres["yaw"]
ctr = np.array([mres["xy"][0], mres["xy"][1], mres["top_z"] - 0.024])
perp = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
ctr2 = ctr - 0.007*perp
dx, dy = ctr2[0]-o["x"], ctr2[1]-o["y"]
print("body-frame target:", dx*np.cos(o["yaw"])+dy*np.sin(o["yaw"]), -dx*np.sin(o["yaw"])+dy*np.cos(o["yaw"]), "rel yaw", yaw-o["yaw"])
r = h.pick([float(v) for v in ctr2], yaw=yaw, width=0.06, lift=0.12)
print("pick:", r)
print("touch:", h.touch())
s2 = eyes.snap()
robot.show(s2["rgb"], "after_pick")
print("cube now:", eyes.find_cube(s2))
print(body.status())
if r.get("ok"):
    rc = h.carry()
    print("carry:", rc)
    body.settle()
    print("touch:", h.touch())
    s3 = eyes.snap(); robot.show(s3["rgb"], "carry")
    print("cube in carry:", eyes.find_cube(s3))
    print(body.status())
