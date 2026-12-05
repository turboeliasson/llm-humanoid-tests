import sys, os, json
sys.path.insert(0, os.getcwd())
import fk, ik, numpy as np, cv2
from robot_sdk import robot
inv = np.linalg.inv
G = json.load(open('grasp2.json')); Mc=np.array(G['Mc']); pp=np.array(G['pp']); cube0=np.array(G['cube'])
sols = json.load(open('ik_sols2.json'))
rgb = np.load('img_pre_rgb.npy'); depth = np.load('img_pre_depth.npy')
obs = robot.observe(); q = obs['joint_pos']
B = fk.base_pose(obs); X = fk.fk(q, B); C = fk.cam_pose(X)
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
mask = cv2.inRange(hsv, (5,120,100), (25,255,255))
ys, xs = np.nonzero(mask)
pts = np.array([fk.deproject(C, x, y, depth[y,x]) for x,y in zip(xs,ys)])
top = pts[pts[:,2] > 1.045]
print("orange", len(pts), "top", len(top), "top x", top[:,0].min().round(4), top[:,0].max().round(4), "y", top[:,1].min().round(4), top[:,1].max().round(4), "z", top[:,2].mean().round(4))
side = pts[pts[:,2] < 1.045]
print("side pts x range", side[:,0].min().round(4), side[:,0].max().round(4), "y", side[:,1].min().round(4), side[:,1].max().round(4))
cube = np.array([(top[:,0].min()+top[:,0].max())/2, (top[:,1].min()+top[:,1].max())/2, 1.025])
print("cube estimate", cube.round(4))
# project points
f = 240/np.tan(np.radians(31))
def proj(p):
    pc = inv(C) @ np.append(p,1)
    return int(320 + f*pc[0]/(-pc[2])), int(240 - f*pc[1]/(-pc[2]))
img = rgb.copy()
pw = (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
for name,col in [('right_thumb_tip',(255,0,0)),('right_index_tip',(0,255,0)),('right_middle_tip',(0,0,255)),('right_ring_tip',(255,0,255))]:
    p = fk.point(X,name)[:3,3]; u,v = proj(p); cv2.circle(img,(u,v),5,col,2); print(name, p.round(4), (u,v))
u,v = proj(pw); cv2.drawMarker(img,(u,v),(0,0,0),cv2.MARKER_CROSS,12,2)
u,v = proj(cube); cv2.drawMarker(img,(u,v),(0,255,255),cv2.MARKER_CROSS,12,2)
robot.show(img[60:300, 300:600], 'overlay')
print("pinch FK", pw.round(4))
# depth near fingertips: compare measured depth at projected tip pixel vs predicted
for name in ['right_index_tip','right_thumb_tip']:
    p = fk.point(X,name)[:3,3]; u,v = proj(p); pc = inv(C)@np.append(p,1)
    print(name, "pred depth", round(-pc[2],4), "meas depth", depth[v,u].round(4))
json.dump(dict(cube=cube.tolist()), open('cube_est.json','w'))

