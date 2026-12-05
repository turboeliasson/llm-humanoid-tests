from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, math, inspect, time
body.start()
body.rest_arms()
body.settle()
print(body.status())
print(inspect.signature(hand["right"].grasp_ik), inspect.signature(hand["right"].carry))

def scan(tag):
    o = body.obs["odometry"]; yaw = o["yaw"]; c, s = math.cos(yaw), math.sin(yaw)
    def world(xb, yb, z): return np.array([o["x"] + c*xb - s*yb, o["y"] + s*xb + c*yb, z])
    print("==== scan", tag, "odo", o)
    for side in ("right", "left"):
        hh = hand[side]; sg = -1.0 if side == "right" else 1.0
        for ry in (-0.7, -0.52, -0.35, -0.15, 0.0, 0.15, 0.35, 0.52, 0.7):
            row = []
            for xb in (0.44, 0.48, 0.52, 0.56):
                cell = []
                for yb in (0.05, 0.12, 0.19, 0.26):
                    e1 = hh.grasp_ik(world(xb, sg*yb, 1.126), yaw + ry, 0.09, hh.LAT)[1]
                    e2 = hh.grasp_ik(world(xb, sg*yb, 1.146), yaw + ry, 0.05, hh.LAT)[1]
                    cell.append("%2d" % min(99, round(1000*max(e1, e2))))
                row.append(" ".join(cell))
            print("%s relyaw %+.2f | " % (side[0], ry) + " | ".join(row))
    print("(cells: worst IK error in mm at hover/lift height; columns x_b 0.44,0.48,0.52,0.56; within each, |y_b| 0.05,0.12,0.19,0.26)")

t0 = time.time()
scan("upright")
print("scan time", round(time.time()-t0, 1))
# lean test, far from the table
pb = kin.point("right_palm"); o = body.obs["odometry"]
body.move({"waist_pitch_joint": 0.18}, 2.0)
body.settle()
st = body.status(); print("leaned:", st["tilt_deg"], st["odometry"], "upright", st["upright"])
pa = kin.point("right_palm"); o2 = body.obs["odometry"]
fwd = lambda p, oo: (p[0]-oo["x"])*math.cos(oo["yaw"]) + (p[1]-oo["y"])*math.sin(oo["yaw"])
print("palm forward of odo: before %.3f after %.3f ; palm z before %.3f after %.3f" % (fwd(pb, o), fwd(pa, o2), pb[2], pa[2]))
scan("leaning 0.18")
body.move({"waist_pitch_joint": 0.0}, 2.0)
body.settle()
print(body.status())
