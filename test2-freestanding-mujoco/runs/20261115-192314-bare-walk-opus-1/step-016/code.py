src = open('walk.py').read()
if 'class TiltComp' not in src:
    src = src.replace("def solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, psiL, psiR, qfull):",
                      "def solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, psiL, psiR, qfull, RLt=None, RRt=None):")
    src = src.replace("""        qL, eL = fk.leg_ik('left', Rz(psiL), tL, qL)
        qR, eR = fk.leg_ik('right', Rz(psiR), tR, qR)""",
"""        qL, eL = fk.leg_ik('left', Rz(psiL) if RLt is None else RLt, tL, qL)
        qR, eR = fk.leg_ik('right', Rz(psiR) if RRt is None else RRt, tR, qR)""")
    src += r'''

def euler_zyx(R):
    psi = math.atan2(R[1,0], R[0,0]); beta = -math.asin(max(-1.0, min(1.0, R[2,0]))); alpha = math.atan2(R[2,1], R[2,2])
    return psi, beta, alpha

class TiltComp:
    def __init__(self, alpha=0.15, gain=1.0, lim=0.12):
        self.t = {'left': np.zeros(2), 'right': np.zeros(2)}; self.alpha = alpha; self.gain = gain; self.lim = lim
        self.raw = {'left': np.zeros(2), 'right': np.zeros(2)}
    def update(self, T, Rl, o, active):
        for s in ('left','right'):
            p, R = fk.point(f'{s}_sole', T)
            psi, b, a = euler_zyx(Rl @ R)
            self.raw[s] = np.array([b, a])
            if active[s] and o['foot'][s]['force_N'] > 80:
                self.t[s] = (1-self.alpha)*self.t[s] + self.alpha*self.gain*np.array([b, a])
            else:
                self.t[s] = 0.85*self.t[s]
            self.t[s] = np.clip(self.t[s], -self.lim, self.lim)
    def R(self, s, psi):
        b, a = self.t[s]
        return Rz(psi) @ fk.axang([0,1,0], b) @ fk.axang([1,0,0], a)
'''
    # integrate into Walker.tick
    old = """        qfull = dict(q); qfull.update(S['upper'])
        qt, ikerr = solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, S['psiL'], S['psiR'], qfull)"""
    new = """        qfull = dict(q); qfull.update(S['upper'])
        if not hasattr(self, 'tc'): self.tc = TiltComp()
        self.tc.update(T, Rl, o, {'left': zL <= 0.001, 'right': zR <= 0.001})
        qt, ikerr = solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, S['psiL'], S['psiR'], qfull,
                               RLt=self.tc.R('left', S['psiL']) if zL <= 0.001 else None, RRt=self.tc.R('right', S['psiR']) if zR <= 0.001 else None)"""
    assert old in src
    src = src.replace(old, new)
    src = src.replace("""p=p, vf=self.vf.tolist(), qerr=""", """p=p, vf=self.vf.tolist(), tilt=[self.tc.t['left'].tolist(), self.tc.t['right'].tolist()], qerr=""")
    src = src.replace("""wL={wL:.2f} p={p} vy=""", """wL={wL:.2f} tilt=({self.tc.t['left'][0]:+.3f},{self.tc.t['left'][1]:+.3f}|{self.tc.t['right'][0]:+.3f},{self.tc.t['right'][1]:+.3f}) p={p} vy=""")
    open('walk.py','w').write(src)

g = open('gait.py').read()
if 'TiltComp' not in g:
    old = """        qfull = dict(q); qfull.update(S['upper'])
        qt, ikerr = walk.solve_pose(S, pl['C'][k] + off, self.Pz, FL, FR, pl['zL'][k], pl['zR'][k], S['psiL'], S['psiR'], qfull)"""
    new = """        qfull = dict(q); qfull.update(S['upper'])
        if not hasattr(W, 'tc'): W.tc = walk.TiltComp()
        actL = sup in ('D','L'); actR = sup in ('D','R')
        W.tc.update(T, Rl, o, {'left': actL, 'right': actR})
        qt, ikerr = walk.solve_pose(S, pl['C'][k] + off, self.Pz, FL, FR, pl['zL'][k], pl['zR'][k], S['psiL'], S['psiR'], qfull,
                                    RLt=W.tc.R('left', S['psiL']) if actL else None, RRt=W.tc.R('right', S['psiR']) if actR else None)"""
    assert old in g
    g = g.replace(old, new)
    g = g.replace("""odo=[o2['odometry']['x'], o2['odometry']['y'], o2['odometry']['yaw']], off=S['off'])""",
                  """odo=[o2['odometry']['x'], o2['odometry']['y'], o2['odometry']['yaw']], off=S['off'], tilt=[W.tc.t['left'].tolist(), W.tc.t['right'].tolist()], raw=[W.tc.raw['left'].tolist(), W.tc.raw['right'].tolist()])""")
    g = g.replace("""F=({r['FLf']:.0f},{r['FRf']:.0f}) copL=""", """tl=({r['tilt'][0][1]:+.3f},{r['tilt'][1][1]:+.3f}) F=({r['FLf']:.0f},{r['FRf']:.0f}) copL=""")
    open('gait.py','w').write(g)

import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
Pz = 0.97
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
W = walk.Walker(S, verbose=25, ki=0.5)
W.tc = walk.TiltComp()
W.blend = ({j: q[j] for j in walk.BODY}, 1.5)
FL = np.array(S['FL']); FR = np.array(S['FR'])
mid = [(FL[0]+FR[0])/2 + 0.005, (FL[1]+FR[1])/2]
S['c'] = mid
h0 = S['Pz']
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), list(FL), list(FR), 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 1.5, lambda s: (mid, Pz, list(FL), list(FR), 0.0, 0.0, 'D'))
print("stand ok", ok)
if ok:
    r = W.log[-1]
    c0 = np.array(r['cm']) + (FL+FR)/2
    steps = [('right', FR), ('left', FL), ('right', FR), ('left', FL)]
    plan = gait.build_plan(FL, FR, steps, T_ss=0.8, T_ds=0.5, Tfirst=0.8, T_init=0.5, c0=c0)
    G = gait.Gait(W, plan, Pz, K=1.5, ki=0.3)
    ok = G.run(verbose=5)
    print("gait ok", ok)
if ok:
    W.verbose = 25
    S['c'] = mid
    ok = walk.run(W, 2.0, lambda s: (mid, Pz, list(FL), list(FR), 0.0, 0.0, 'D'))
print("final ok", ok, "odo", W.o['odometry'])
W.save()

