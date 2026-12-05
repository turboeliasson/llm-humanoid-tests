from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2
body.start()
body.settle()
print("odo", body.status()["odometry"], "holding", body.status()["holding"])

def measure(s):
    c = eyes.find_cube(s)
    if c is None: return None
    rgb = np.asarray(s["rgb"]).astype(int); P = np.asarray(s["points"])
    m = (rgb[...,0]>150)&(rgb[...,1]>60)&(rgb[...,1]<190)&(rgb[...,2]<90)
    pts = P[m]; top = pts[np.abs(pts[:,2]-c["top_z"])<0.006]
    if len(top) < 30: return {"xy": [float(c["center"][0]), float(c["center"][1])], "yaw": None, "top_z": float(c["top_z"]), "n": len(top)}
    rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
    box = cv2.boxPoints(rect); e = box[1]-box[0]
    ang = np.arctan2(e[1],e[0])
    yaw = float((ang + np.pi/4) % (np.pi/2) - np.pi/4)
    return {"xy": [float(rect[0][0]), float(rect[0][1])], "size": rect[1], "yaw": yaw, "top_z": float(c["top_z"]), "n": len(top)}

eyes.look(yaw=0.0, pitch=0.45); body.wait(0.5)
s = eyes.snap(); robot.show(s["rgb"], "far_view")
m = measure(s); print("cube from afar:", m)
if m and m["top_z"] > 0.9:
    gx, gy = -0.14, m["xy"][1] + 0.20
    print("walking to stance", gx, gy)
    w = body.walk_to(gx, gy, yaw=0.0, tol=0.06)
    print("walk:", w)
    body.settle()
    o = body.status()["odometry"]; print("odo", o)
    eyes.look(yaw=0.0, pitch=0.75); body.wait(0.5)
    s = eyes.snap(); robot.show(s["rgb"], "at_stance")
    m = measure(s); print("cube at stance:", m)
    if m:
        dx, dy = m["xy"][0]-o["x"], m["xy"][1]-o["y"]
        print("body-frame cube: x_b %.3f y_b %.3f" % (dx*np.cos(o["yaw"])+dy*np.sin(o["yaw"]), -dx*np.sin(o["yaw"])+dy*np.cos(o["yaw"])), "rel yaw", None if m["yaw"] is None else m["yaw"]-o["yaw"])
    print("left tips", kin.point("left_middle_tip"), "right palm", kin.point("right_palm"))
print(body.status())
