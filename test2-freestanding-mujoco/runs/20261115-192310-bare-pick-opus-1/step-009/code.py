import sys, os
sys.path.insert(0, os.getcwd())
src = open('ctl.py').read()
# replace gains & compute_tau with COM-feedback balance
src = src.replace('''        if 'ankle_pitch' in j: kp[j]=500; kd[j]=15
        elif 'ankle_roll' in j: kp[j]=150; kd[j]=4
        else: kp[j]=900; kd[j]=15''', '''        if 'ankle_pitch' in j: kp[j]=ANK_KP; kd[j]=3
        elif 'ankle_roll' in j: kp[j]=150; kd[j]=4
        else: kp[j]=1500; kd[j]=20''')
src = src.replace("MASS = 74.578", "MASS = 74.578\nANK_KP = 30.0")
new_tau = '''    def compute_tau(self, obs):
        q = obs['joint_pos']; imu = obs['imu']
        R = fk.rpy_to_R(imu['roll'], imu['pitch'], 0.0)
        X = fk.fk(q, fk.T(R, [0,0,0]))
        c, _ = fk.com(X)
        ls = fk.point(X,'left_sole')[:3,3]; rs = fk.point(X,'right_sole')[:3,3]
        mid = (ls[:2]+rs[:2])/2
        cs = c[:2] - mid
        if getattr(self, 'cs_prev', None) is None: self.cs_prev = cs; self.v = np.zeros(2)
        v = (cs - self.cs_prev)/0.02
        self.v = 0.6*self.v + 0.4*v
        self.cs_prev = cs
        self.com_sole = cs
        xref = self.xref if hasattr(self,'xref') else 0.005
        p = cs[0] + self.Kx*(cs[0]-xref) + self.Kv*self.v[0]
        p = float(np.clip(p, -0.07, 0.09))
        self.p_des = p
        tau = {}
        for s, so in [('left', ls), ('right', rs)]:
            a = X[s+'_ankle_pitch_link'][:3,3]
            F = float(np.clip(obs['foot'][s]['force_N'], 50, 900))
            pa = mid[0] + p - a[0]
            # remove the PD contribution so the net torque is the desired one
            pd = ANK_KP*(self.target[s+'_ankle_pitch_joint'] - q[s+'_ankle_pitch_joint'])
            tau[s+'_ankle_pitch_joint'] = float(np.clip(F*pa - pd*self.cancel_pd, -64, 64))
        tau.update(self.extra_tau)
        return tau
'''
import re
start = src.index('    def compute_tau(self, obs):')
end = src.index('    def tick(self, n=1):')
src = src[:start] + new_tau + src[end:]
src = src.replace("        self.com_ref = None", "        self.com_ref = None\n        self.Kx = 1.0; self.Kv = 0.35; self.cancel_pd = 0.0; self.xref = 0.005; self.cs_prev=None; self.p_des=0.0")
src = src.replace("comx=float(self.com_sole[0]), comy=float(self.com_sole[1]),", "comx=float(self.com_sole[0]), comy=float(self.com_sole[1]), pdes=self.p_des,")
src = src.replace("com_sole=({r['comx']:+.3f},{r['comy']:+.3f})", "com=({r['comx']:+.3f},{r['comy']:+.3f}) pd={r['pdes']:+.3f}")
open('ctl.py','w').write(src)
if os.path.exists('targets.json'): os.remove('targets.json')
from robot_sdk import robot
robot.reset()
import ctl, fk, numpy as np
ctl.setup_gains()
c = ctl.Ctl()
c.hold(3.0)
c.report(10)
if not c.fall_check():
    c.move({'head_pitch_joint': 0.7}, 1.0); c.hold(1.0)
    c.report(25)
    img = robot.camera(); o = c.obs
    B = fk.base_pose(o); X = fk.fk(o['joint_pos'], B); C = fk.cam_pose(X)
    import cv2
    hsv = cv2.cvtColor(img['rgb'], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (5,120,100), (25,255,255))
    ys, xs = np.nonzero(mask); d = img['depth_m']
    if len(xs):
        pts = np.array([fk.deproject(C, x, y, d[y,x]) for x,y in zip(xs,ys)])
        np.save('cube_pts.npy', pts)
        print("cube pts", len(pts), "mean", pts.mean(0), "min", pts.min(0), "max", pts.max(0))
        top = pts[pts[:,2] > pts[:,2].max()-0.004]
        print("top face", len(top), top.mean(0), top.min(0), top.max(0))
    robot.show(img['rgb'], 'cam')
    print("base", B[:3,3], "cam", C[:3,3])
c.save()

