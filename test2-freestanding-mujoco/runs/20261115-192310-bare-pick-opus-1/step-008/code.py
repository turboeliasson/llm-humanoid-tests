import sys, os
sys.path.insert(0, os.getcwd())
ctl_src = r'''
import sys, os, json, numpy as np
sys.path.insert(0, os.getcwd())
import fk
from robot_sdk import robot

LEGJ = [s+j for s in ['left_','right_'] for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint','ankle_pitch_joint','ankle_roll_joint']]
WAIST = ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
HEAD = ['head_pitch_joint','head_yaw_joint']
RARM = ['right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint','right_elbow_joint','right_wrist_roll_joint','right_wrist_pitch_joint','right_wrist_yaw_joint']
LARM = [j.replace('right','left') for j in RARM]
RHAND = [j for j in robot.JOINTS if j.startswith('rh_')]
NOM = {'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,
       'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25}
MASS = 74.578

def setup_gains():
    kp={}; kd={}
    for j in LEGJ:
        if 'ankle_pitch' in j: kp[j]=500; kd[j]=15
        elif 'ankle_roll' in j: kp[j]=150; kd[j]=4
        else: kp[j]=900; kd[j]=15
    for j in WAIST: kp[j]=1500; kd[j]=50
    robot.set_gains(kp=kp, kd=kd)

class Ctl:
    def __init__(self, target=None, Kd_b=30.0, Kp_b=0.0, log=True):
        self.obs = robot.observe()
        if target is None:
            if os.path.exists('targets.json'):
                target = json.load(open('targets.json'))
            else:
                target = {j: self.obs['joint_pos'][j] for j in robot.JOINTS}
                target.update(NOM)
                for j in WAIST+['left_hip_roll_joint','right_hip_roll_joint','left_hip_yaw_joint','right_hip_yaw_joint','left_ankle_roll_joint','right_ankle_roll_joint']: target[j]=0.0
        self.target = dict(target)
        self.Kd_b = Kd_b; self.Kp_b = Kp_b
        self.extra_tau = {}
        self.logrows = []
        self.verbose = log
        self.com_ref = None
    def compute_tau(self, obs):
        q = obs['joint_pos']; imu = obs['imu']
        R = fk.rpy_to_R(imu['roll'], imu['pitch'], 0.0)
        X = fk.fk(q, fk.T(R, [0,0,0]))
        c, _ = fk.com(X)
        self.com_rel = {}
        tau = {}
        gy = imu['gyro'][1]
        for s in ['left','right']:
            a = X[s+'_ankle_pitch_link'][:3,3]
            dx = c[0]-a[0]
            ff = MASS*9.81*dx/2.0
            tau[s+'_ankle_pitch_joint'] = float(np.clip(ff + self.Kd_b*gy, -60, 60))
            self.com_rel[s] = dx
        # com relative to mid-sole
        ls = fk.point(X,'left_sole')[:3,3]; rs = fk.point(X,'right_sole')[:3,3]
        self.com_sole = c[:2] - (ls[:2]+rs[:2])/2
        tau.update(self.extra_tau)
        return tau
    def tick(self, n=1):
        for _ in range(n):
            tau = self.compute_tau(self.obs)
            robot.command(q=self.target, tau=tau)
            self.obs = robot.step(1)
            self.row()
        return self.obs
    def row(self):
        o = self.obs; f = o['foot']
        r = dict(t=o['time'], pitch=o['imu']['pitch'], roll=o['imu']['roll'], Fl=f['left']['force_N'], Fr=f['right']['force_N'],
                 copL=f['left']['cop_xy_in_sole'], copR=f['right']['cop_xy_in_sole'], comx=float(self.com_sole[0]), comy=float(self.com_sole[1]),
                 ox=o['odometry']['x'], oy=o['odometry']['y'])
        self.logrows.append(r)
    def report(self, every=25):
        for r in self.logrows[::every]+[self.logrows[-1]]:
            cl = r['copL']; cr = r['copR']
            print(f"t={r['t']:.2f} p={r['pitch']:+.3f} r={r['roll']:+.3f} Fl={r['Fl']:.0f} Fr={r['Fr']:.0f} copL={cl} copR={cr} com_sole=({r['comx']:+.3f},{r['comy']:+.3f}) od=({r['ox']:.3f},{r['oy']:.3f})")
        self.logrows = []
    def move(self, goal, T):
        start = {j: self.target[j] for j in goal}
        N = max(1, int(round(T/0.02)))
        for i in range(1, N+1):
            s = i/N; s = 3*s*s-2*s*s*s
            for j in goal: self.target[j] = start[j] + (goal[j]-start[j])*s
            self.tick(1)
        return self.obs
    def hold(self, T):
        return self.tick(max(1,int(round(T/0.02))))
    def save(self):
        json.dump(self.target, open('targets.json','w'))
    def fall_check(self):
        return abs(self.obs['imu']['pitch'])>0.5 or abs(self.obs['imu']['roll'])>0.5
'''
open('ctl.py','w').write(ctl_src)
if os.path.exists('targets.json'): os.remove('targets.json')
from robot_sdk import robot
r = robot.reset()
print("reset ->", r)
import ctl
obs = robot.observe()
print("t", obs['time'], "pitch", obs['imu']['pitch'], "feet", obs['foot'], "odom", obs['odometry'])
ctl.setup_gains()
c = ctl.Ctl()
c.hold(3.0)
c.report(10)
c.save()
o = c.obs
print({j: round(o['joint_pos'][j],3) for j in ctl.LEGJ})

