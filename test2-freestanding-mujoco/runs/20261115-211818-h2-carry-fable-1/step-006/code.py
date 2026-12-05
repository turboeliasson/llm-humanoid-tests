from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2
body.start()
h = hand["right"]
h.release()
body.rest_arms()
body.settle()
print(body.status()["odometry"], body.status()["holding"])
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
ctr = [mres["xy"][0], mres["xy"][1], mres["top_z"] - 0.024]
yaw = mres["yaw"]
# pre-position the open hand above the cube so the body balances with the arm extended
hov = [ctr[0], ctr[1], ctr[2] + 0.10]
r0 = h.reach(hov, yaw, 0.06, 3.0)
print("reach:", r0)
body.wait(1.5)
tt = np.array(kin.point("right_thumb_tip")); it = np.array(kin.point("right_index_tip")); mt = np.array(kin.point("right_middle_tip"))
mid = (tt + (it+mt)/2)/2
print("thumb", tt, "index", it, "middle", mt)
print("tip midpoint", mid, "target", hov, "err xy", mid[:2]-np.array(hov[:2]))
print("odo", body.status()["odometry"], "tilt", body.status()["tilt_deg"])
s1 = eyes.snap(); robot.show(s1["rgb"], "hover")
