import sys, os, json
sys.path.insert(0, os.getcwd())
import fk, ik, ctl, numpy as np, cv2
from robot_sdk import robot
G = json.load(open('grasp2.json')); Mc=np.array(G['Mc']); pp=np.array(G['pp'])
feet = {k: np.array(v) for k,v in json.load(open('feet.json')).items()}
cube = np.array(json.load(open('cube_feet.json'))['cube'])
corr = np.array(json.load(open('corr.json'))['corr'])
u_h = Mc[:,0]; up_h = Mc[:,2]; R_wh = Mc.T
mid_f = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
ctl.setup_gains()
C = ctl.Ctl()
hq_sq = {j: C.target[j] for j in C.target if j.startswith('rh_right_')}
def solve(p):
    o = robot.observe(); q = dict(o['joint_pos']); q.update(hq_sq)
    B0 = fk.base_from_feet(o['joint_pos'], feet)
    qq,B,sol = ik.solve(q, B0, feet, fk.T(R_wh, p-R_wh@pp), pp, mid_f[:2]+np.array([0.005,0]), u_h=u_h, up_h=up_h, w_up=0.5, w_waist=0.3)
    return {j: float(qq[j]) for j in ik.VARJ}
def pinch_meas(C):
    o = C.obs; B = fk.base_from_feet(o['joint_pos'], feet); X = fk.fk(o['joint_pos'], B)
    return (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
def touch(C): 
    t = C.obs['touch']['right']; return {k: round(v,2) for k,v in t.items()}
def cube_cam(C):
    o = C.obs; B = fk.base_from_feet(o['joint_pos'], feet); X = fk.fk(o['joint_pos'], B); Cm = fk.cam_pose(X)
    img = robot.camera(); rgb = img['rgb']; d = img['depth_m']
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); m = cv2.inRange(hsv, (5,120,100), (25,255,255))
    ys, xs = np.nonzero(m)
    if len(xs)==0: return None, rgb
    pts = np.array([fk.deproject(Cm, x, y, d[y,x]) for x,y in zip(xs,ys)])
    return pts, rgb
g1 = solve(cube+corr+np.array([-0.02,0,0.09]))
C.move(g1, 1.5)
print("mid-lift touch", touch(C), "pinch", pinch_meas(C).round(4))
g2 = solve(cube+corr+np.array([-0.05,0,0.145]))
C.move(g2, 1.5)
print("lifted touch", touch(C), "pinch", pinch_meas(C).round(4))
ok = True; t0 = C.obs['time']; minT = 99
imgs=[]
for k in range(5):
    for i in range(50):
        C.tick(1)
        t = C.obs['touch']['right']; grip = min(t['thumb'], max(t['index'], t['middle'])); minT = min(minT, grip)
        if grip < 0.3: ok=False
    pts, rgb = cube_cam(C)
    pz = pinch_meas(C)
    if pts is not None:
        zlo = np.percentile(pts[:,2], 2); zhi = np.percentile(pts[:,2], 98)
        print(f"t={C.obs['time']:.2f} touch={touch(C)} pinch_z={pz[2]:.4f} cube pts n={len(pts)} z[2%]={zlo:.4f} z[98%]={zhi:.4f} x~{np.median(pts[:,0]):.3f} y~{np.median(pts[:,1]):.3f} pitch={C.obs['imu']['pitch']:+.3f} Fl={C.obs['foot']['left']['force_N']:.0f} Fr={C.obs['foot']['right']['force_N']:.0f}")
        if zlo < 1.10: ok=False
    else:
        print("no cube pixels"); 
    if k in (0,4): imgs.append(rgb)
print("hold duration", round(C.obs['time']-t0,2), "min grip force", round(minT,2), "fall?", C.fall_check())
robot.show(imgs[0][0:300,280:640], 'hold start'); robot.show(imgs[-1][0:300,280:640], 'hold end')
C.report(50)
C.save()
if ok and not C.fall_check():
    print("TASK_COMPLETE")
else:
    print("checks not all passed; continuing to hold")

