from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2
body.start()
h = hand["right"]
body.settle()
o = body.status()["odometry"]; print("odo", o)
eyes.look(yaw=0.0, pitch=0.75); body.wait(0.4)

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

mres, s = measure(); print("measure:", mres)
yaw = mres["yaw"]
ctr = np.array([mres["xy"][0], mres["xy"][1], mres["top_z"] - 0.024])
perp = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
c = ctr - 0.005*perp

# lean the trunk slightly toward the table, like a person reaching across it (find the joint's forward sign first)
x0 = kin.point("right_palm")[0]
body.move({"waist_pitch_joint": 0.04}, 0.8)
sgn = 1.0 if kin.point("right_palm")[0] > x0 else -1.0
print("waist sign", sgn)
body.move({"waist_pitch_joint": sgn*0.16}, 1.5)
body.settle()
print("odo leaned", body.status()["odometry"], "tilt", body.status()["tilt_deg"])

OPEN = 0.05 + 2*0.02
r0 = h.reach(c + [0,0,0.10], yaw, OPEN, 3.0)
print("hover reach:", r0)
ok = r0["ok"]
if ok:
    body.wait(1.2)
    print("hold err mm:", round(body.hold["right"].get("err", 9)*1000, 1), "odo", body.status()["odometry"])
    tt = np.array(kin.point("right_thumb_tip")); it = np.array(kin.point("right_index_tip")); mt = np.array(kin.point("right_middle_tip"))
    ax = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    for n, p in (("thumb", tt), ("index", it), ("middle", mt)):
        d = p - ctr; print(n, "axis %.3f perp %.3f z %.3f" % (d@ax, d@perp, p[2]))
    ok = body.hold["right"].get("err", 9) < 0.006

def retreat():
    try:
        h.reach(c + [0,0,0.20], yaw, 0.085, 1.5)
        h.reach([c[0]-0.22, c[1], c[2]+0.20], yaw, 0.085, 1.8)
    except Exception as e:
        print("retreat err", e)
    h.free(); body.holding.pop("right", None)
    body.rest_arms()
    body.move({"waist_pitch_joint": 0.0}, 1.5)

if not ok:
    print("hover not accurate enough; retreating")
    retreat()
else:
    r = h.pick([float(v) for v in c], yaw=yaw, width=0.05, lift=0.12, clearance=0.02, squeeze=0.018)
    print("pick:", r)
    print("touch:", h.touch())
    if r.get("ok"):
        rc = h.carry(); print("carry:", rc)
        body.move({"waist_pitch_joint": 0.0}, 1.5)
        body.settle()
        print("touch after carry:", h.touch())
        eyes.look(yaw=0.0, pitch=0.75); body.wait(0.4)
        s3 = eyes.snap(); robot.show(s3["rgb"], "carry")
        print("cube seen:", eyes.find_cube(s3))
    else:
        s2 = eyes.snap(); robot.show(s2["rgb"], "pick_failed")
        retreat()
        eyes.look(yaw=0.0, pitch=0.75); body.wait(0.4)
        s3 = eyes.snap(); robot.show(s3["rgb"], "after_retreat")
        print("cube seen:", eyes.find_cube(s3))
print(body.status())
