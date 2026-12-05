import sys, os
sys.path.insert(0, os.getcwd())
extra = r'''

def base_pose(obs, q=None):
    """Estimate pelvis world pose from IMU + odometry + foot FK (feet assumed on floor)."""
    imu = obs['imu']; od = obs['odometry']
    R = rpy_to_R(imu['roll'], imu['pitch'], od['yaw'])
    q = q or obs['joint_pos']
    X = fk(q)
    zs = []
    for s in ['left_sole','right_sole']:
        p = R @ point(X, s)[:3,3]
        zs.append(p[2])
    z = -min(zs)
    return T(R, [od['x'], od['y'], z])

def deproject(C, u, v, d, W=640, H=480, fovy=62.0):
    f = (H/2)/np.tan(np.radians(fovy)/2)
    pc = np.array([(u - W/2)/f*d, -(v - H/2)/f*d, -d, 1.0])
    return (C @ pc)[:3]
'''
src = open('fk.py').read()
if 'def base_pose' not in src:
    open('fk.py','w').write(src + extra)
import importlib, fk; importlib.reload(fk)
import numpy as np, cv2
from robot_sdk import robot

obs = robot.move_joints({'head_pitch_joint': 0.45}, 1.0)
for k in range(10):
    obs = robot.step(5)
    print(f"t={obs['time']:.2f} roll={obs['imu']['roll']:+.4f} pitch={obs['imu']['pitch']:+.4f} Fl={obs['foot']['left']['force_N']:.1f} Fr={obs['foot']['right']['force_N']:.1f} copL={obs['foot']['left']['cop_xy_in_sole']} copR={obs['foot']['right']['cop_xy_in_sole']} odom={obs['odometry']}")
img = robot.camera()
rgb = img['rgb']; depth = img['depth_m']
q = obs['joint_pos']
B = fk.base_pose(obs)
X = fk.fk(q, B)
C = fk.cam_pose(X)
print("pelvis world", B[:3,3], "cam world", C[:3,3], "look", -C[:3,2])
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
# orange: hue ~5-25 in opencv scale
mask = cv2.inRange(hsv, (5,120,100), (25,255,255))
ys, xs = np.nonzero(mask)
print("orange pixels", len(xs))
if len(xs):
    u, v = xs.mean(), ys.mean()
    pts = np.array([fk.deproject(C, x, y, depth[y,x]) for x,y in zip(xs,ys)])
    print("orange pix center", u, v, "world mean", pts.mean(0), "min", pts.min(0), "max", pts.max(0))
    np.save('cube_pts.npy', pts)
# sample world coords for some pixels: table
for (u,v) in [(320,240),(320,470),(100,400),(540,400)]:
    print((u,v), depth[v,u], fk.deproject(C,u,v,depth[v,u]))
robot.show(rgb, 'head_cam')

