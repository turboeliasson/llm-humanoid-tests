import sys, os, json
sys.path.insert(0, os.getcwd())
import fk, numpy as np, cv2
from robot_sdk import robot
inv = np.linalg.inv
add = r'''

def base_from_feet(q, feet_w, imu=None):
    """pelvis pose from leg FK, given world poses of left_sole/right_sole (4x4). Averages both feet."""
    X = fk(q)
    Ps=[]; Rs=[]
    for s in ['left_sole','right_sole']:
        P = point(X, s)
        Bw = feet_w[s] @ np.linalg.inv(P)
        Ps.append(Bw[:3,3]); Rs.append(Bw[:3,:3])
    R = Rs[0]
    from scipy.spatial.transform import Rotation as _R
    R = _R.from_matrix(np.stack(Rs)).mean().as_matrix()
    return T(R, np.mean(Ps,axis=0))
'''
s = open('fk.py').read()
if 'def base_from_feet' not in s: open('fk.py','w').write(s+add)
import importlib; importlib.reload(fk)
obs = robot.observe(); q = obs['joint_pos']
# define feet world poses: flat, yaw 0, at positions estimated now from odometry+IMU (constant from now on)
if not os.path.exists('feet.json'):
    B = fk.base_pose(obs); X = fk.fk(q, B)
    feet = {}
    for s_ in ['left_sole','right_sole']:
        P = fk.point(X, s_); P[:3,:3] = np.eye(3); P[2,3] = 0.0; feet[s_] = P.tolist()
    # use the mid-x from the IK-time estimate to stay consistent with earlier numbers
    json.dump(feet, open('feet.json','w'))
feet = {k: np.array(v) for k,v in json.load(open('feet.json')).items()}
print("feet", feet['left_sole'][:3,3].round(4), feet['right_sole'][:3,3].round(4))
Bf = fk.base_from_feet(q, feet)
Bo = fk.base_pose(obs)
print("base from feet", Bf[:3,3].round(4), "base from odom", Bo[:3,3].round(4))
from scipy.spatial.transform import Rotation as R_
print("feet-based rpy", R_.from_matrix(Bf[:3,:3]).as_euler('xyz').round(4), "imu", obs['imu']['roll'], obs['imu']['pitch'])
X = fk.fk(q, Bf); C = fk.cam_pose(X)
img = robot.camera(); rgb = img['rgb']; depth = img['depth_m']
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
mask = cv2.inRange(hsv, (5,120,100), (25,255,255))
ys, xs = np.nonzero(mask)
pts = np.array([fk.deproject(C, x, y, depth[y,x]) for x,y in zip(xs,ys)])
vals = hsv[ys,xs,2]
print("z hist", np.histogram(pts[:,2], bins=10))
top = pts[np.abs(pts[:,2]-1.05)<0.003]
print("top band n", len(top), "x pct", np.percentile(top[:,0],[0,2,50,98,100]).round(4), "y pct", np.percentile(top[:,1],[0,2,50,98,100]).round(4))
print("x hist top", np.histogram(top[:,0], bins=12))
# check: brightness of top vs others
print("V mean top-band", vals[np.abs(pts[:,2]-1.05)<0.003].mean(), "others", vals[np.abs(pts[:,2]-1.05)>=0.003].mean())
pw = (X['rh_right_hand_C_MC']@np.append(np.array(json.load(open('grasp2.json'))['pp']),1))[:3]
print("pinch FK (feet frame)", pw.round(4))
m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
robot.show(np.concatenate([rgb[60:300,300:600], m3[60:300,300:600]],axis=1), 'cube+mask')
np.save('img2_rgb.npy', rgb); np.save('img2_depth.npy', depth)

