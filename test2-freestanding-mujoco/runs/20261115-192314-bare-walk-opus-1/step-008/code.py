
code = r'''
import os, sys, json, math, numpy as np
sys.path.insert(0, os.getcwd())
import fk
from robot_sdk import robot

BODY = [j for j in robot.JOINTS if not (j.startswith('lh_') or j.startswith('rh_'))]
MASS = {n: fk.BYNAME[n]['mass_kg'] for n in fk.ORDER}
CIL = {n: np.array(fk.BYNAME[n]['com_in_link'], float) for n in fk.ORDER}
CHILD = {}
for n in fk.ORDER:
    p = fk.BYNAME[n]['parent']
    if p is not None: CHILD.setdefault(p, []).append(n)
def _sub(n):
    out = [n]
    for c in CHILD.get(n, []): out += _sub(c)
    return out
JLINK = {fk.BYNAME[n]['_jn']: n for n in fk.ORDER if fk.BYNAME[n]['_jn']}
SUB = {j: _sub(JLINK[j]) for j in BODY}
LEGSET = {s: set(fk.LEG[s]) for s in ('left','right')}
MG = fk.TOTAL_MASS*9.81
UPPER0 = {'left_shoulder_pitch_joint':0.35,'right_shoulder_pitch_joint':0.35,'left_shoulder_roll_joint':0.18,
          'right_shoulder_roll_joint':-0.18,'left_elbow_joint':0.87,'right_elbow_joint':0.87}

def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def horiz(v, up):
    return v - (v@up)*up

def ff_torques(q, Rimu, wL):
    T = fk.fk_all(q)
    g = Rimu.T @ np.array([0,0,-9.81]); up = -g/9.81
    C = {n: T[n][1] + T[n][0] @ CIL[n] for n in fk.ORDER}
    ctot = sum(MASS[n]*C[n] for n in fk.ORDER)/fk.TOTAL_MASS
    sL = fk.point('left_sole', T)[0]; sR = fk.point('right_sole', T)[0]
    base = wL*sL + (1-wL)*sR
    d = horiz(ctot - base, up)
    d[0] = np.clip(d[0], -0.07, 0.08); d[1] = np.clip(d[1], -0.025, 0.025)
    copL = sL + d; copR = sR + d
    tau = {}
    for j in BODY:
        n = JLINK[j]; R, o = T[n]
        a = R @ fk.BYNAME[n]['_ax']
        m = np.zeros(3)
        for k in SUB[j]: m += np.cross(C[k]-o, MASS[k]*g)
        if j in LEGSET['left']: m += np.cross(copL - o, wL*MG*up)
        if j in LEGSET['right']: m += np.cross(copR - o, (1-wL)*MG*up)
        tau[j] = float(-a @ m)
    return tau, ctot, sL, sR, T

def set_gains(swing=None):
    kp = {}; kd = {}
    for s in ('left','right'):
        for j in ['hip_pitch','hip_roll','hip_yaw','knee']:
            kp[f'{s}_{j}_joint'] = 2000.0; kd[f'{s}_{j}_joint'] = 25.0
        if s == swing:
            kp[f'{s}_ankle_pitch_joint'] = 300.0; kd[f'{s}_ankle_pitch_joint'] = 3.0
            kp[f'{s}_ankle_roll_joint'] = 200.0; kd[f'{s}_ankle_roll_joint'] = 2.0
        else:
            kp[f'{s}_ankle_pitch_joint'] = 1000.0; kd[f'{s}_ankle_pitch_joint'] = 6.0
            kp[f'{s}_ankle_roll_joint'] = 500.0; kd[f'{s}_ankle_roll_joint'] = 4.0
    for j in ['waist_pitch_joint','waist_roll_joint','waist_yaw_joint']:
        kp[j] = 1500.; kd[j] = 40.
    robot.set_gains(kp=kp, kd=kd)

def measure(o):
    q = o['joint_pos']; Rimu = fk.quat2mat(o['imu']['quat_wxyz'])
    yaw = math.atan2(Rimu[1,0], Rimu[0,0])
    Rl = Rz(-yaw) @ Rimu
    return q, Rimu, Rl, yaw

def init_state(o, Pz=None):
    q, Rimu, Rl, yaw = measure(o)
    T = fk.fk_all(q)
    S = {}
    for s, key in (('left','L'),('right','R')):
        p, R = fk.point(f'{s}_sole', T)
        v = Rl @ p; Rw = Rl @ R
        S['F'+key] = [float(v[0]), float(v[1])]
        S['z'+key] = 0.0
        S['psi'+key] = float(math.atan2(Rw[1,0], Rw[0,0]))
        S['h'+key] = float(-v[2])
        S['q'+key] = [float(q[j]) for j in fk.LEG[s]]
    S['Pz'] = float((S['hL']+S['hR'])/2) if Pz is None else Pz
    S['off'] = [0.0, 0.0]
    S['P'] = [0.0, 0.0, S['Pz']]
    S['upper'] = {j: float(q[j]) for j in BODY if j not in LEGSET['left'] and j not in LEGSET['right']}
    return S

def solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, psiL, psiR, qfull):
    P = np.array([S['P'][0], S['P'][1], Pz], float)
    qL = np.array(S['qL']); qR = np.array(S['qR'])
    q = dict(qfull)
    for it in range(3):
        tL = np.array([FL[0]-P[0], FL[1]-P[1], zL-P[2]])
        tR = np.array([FR[0]-P[0], FR[1]-P[1], zR-P[2]])
        qL, eL = fk.leg_ik('left', Rz(psiL), tL, qL)
        qR, eR = fk.leg_ik('right', Rz(psiR), tR, qR)
        for j, v in zip(fk.LEG['left'], qL): q[j] = float(v)
        for j, v in zip(fk.LEG['right'], qR): q[j] = float(v)
        c = fk.com(q)
        P[0] = c_cmd[0] - c[0]; P[1] = c_cmd[1] - c[1]
    S['qL'] = [float(x) for x in qL]; S['qR'] = [float(x) for x in qR]
    S['P'] = [float(P[0]), float(P[1]), float(Pz)]
    return q, max(eL, eR)

class Walker:
    def __init__(self, S, logf=None, ki=1.5, verbose=10):
        self.S = S; self.o = robot.observe(); self.log = []
        self.ki = ki; self.verbose = verbose; self.k = 0; self.blend = None
        self.aborted = False
    def tick(self, c_des, Pz, FL, FR, zL, zR, support, wL=None):
        S = self.S; o = self.o
        q, Rimu, Rl, yaw = measure(o)
        if wL is None:
            if support == 'L': wL = 1.0
            elif support == 'R': wL = 0.0
            else:
                a = np.array(FL); b = np.array(FR); c = np.array(c_des)
                t = (c-b)@(a-b)/max(1e-6, (a-b)@(a-b)); wL = float(np.clip(t, 0, 1))
        tau, ctot, sL, sR, T = ff_torques(q, Rimu, wL)
        sref = wL*sL + (1-wL)*sR
        cm = (Rl @ (ctot - sref))[:2]
        Fref = wL*np.array(FL) + (1-wL)*np.array(FR)
        cd = np.array(c_des) - Fref
        err = cd - cm
        off = np.array(S['off']) + self.ki*err*0.02
        off = np.clip(off, -0.05, 0.05); S['off'] = [float(off[0]), float(off[1])]
        c_cmd = np.array(c_des) + off
        qfull = dict(q); qfull.update(S['upper'])
        qt, ikerr = solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, S['psiL'], S['psiR'], qfull)
        cmd = {j: qt[j] for j in BODY}
        if self.blend is not None:
            b = min(1.0, self.k*0.02/self.blend[1])
            cmd = {j: (1-b)*self.blend[0][j] + b*cmd[j] for j in BODY}
        robot.command(q=cmd, tau=tau)
        self.o = o2 = robot.step(1)
        f = o2['foot']
        rec = dict(t=o2['time'], cm=cm.tolist(), cd=cd.tolist(), off=S['off'], roll=o2['imu']['roll'], pitch=o2['imu']['pitch'],
                   FLf=f['left']['force_N'], FRf=f['right']['force_N'], copL=f['left']['cop_xy_in_sole'], copR=f['right']['cop_xy_in_sole'],
                   odo=[o2['odometry']['x'], o2['odometry']['y'], o2['odometry']['yaw']], ik=ikerr, wL=wL,
                   tauA=[tau['left_ankle_pitch_joint'], tau['right_ankle_pitch_joint'], tau['left_ankle_roll_joint'], tau['right_ankle_roll_joint']],
                   meas=[o2['joint_torque'][j] for j in ['left_ankle_pitch_joint','right_ankle_pitch_joint','left_ankle_roll_joint','right_ankle_roll_joint']])
        self.log.append(rec)
        if self.verbose and self.k % self.verbose == 0:
            cl = f['left']['cop_xy_in_sole']; cr = f['right']['cop_xy_in_sole']
            print(f"t={rec['t']:.2f} cm=({cm[0]:+.3f},{cm[1]:+.3f}) cd=({cd[0]:+.3f},{cd[1]:+.3f}) off=({off[0]:+.3f},{off[1]:+.3f}) r={rec['roll']:+.3f} p={rec['pitch']:+.3f} F=({rec['FLf']:.0f},{rec['FRf']:.0f}) copL={None if cl is None else [round(x,3) for x in cl]} copR={None if cr is None else [round(x,3) for x in cr]} wL={wL:.2f} odo=({rec['odo'][0]:.3f},{rec['odo'][1]:.3f},{rec['odo'][2]:.3f}) tauA={[round(x,1) for x in rec['tauA']]} meas={[round(x,1) for x in rec['meas']]}")
        self.k += 1
        if abs(rec['roll']) > 0.35 or abs(rec['pitch']) > 0.35:
            self.aborted = True
        return rec
    def save(self, fn='state.json'):
        json.dump(self.S, open(fn,'w'))
        json.dump(self.log, open('log_%d.json' % int(self.o['time']*1000), 'w'))

def smooth(s):
    s = min(max(s,0.0),1.0); return 0.5 - 0.5*math.cos(math.pi*s)
'''
open('walk.py','w').write(code)
import os, sys
sys.path.insert(0, os.getcwd())
import walk, fk, numpy as np
from robot_sdk import robot
o = robot.observe()
q = o['joint_pos']; R = np.eye(3)
tau, ctot, sL, sR, T = walk.ff_torques(q, R, 0.5)
for j in walk.BODY[:15]: print(j, round(tau[j],2))
print("arm", {j: round(tau[j],2) for j in ['left_shoulder_pitch_joint','left_elbow_joint','left_shoulder_roll_joint']})
print("ctot", ctot, "sL", sL)
S = walk.init_state(o)
print(S)

