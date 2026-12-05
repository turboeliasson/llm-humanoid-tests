src = open('walk.py').read()
if 'acc_p=None' not in src:
    src = src.replace("def ff_torques(q, Rimu, wL, d_override=None):", "def ff_torques(q, Rimu, wL, d_override=None, acc_p=None):")
    src = src.replace("""        if j in LEGSET['left']: m += np.cross(copL - o, wL*MG*up)
        if j in LEGSET['right']: m += np.cross(copR - o, (1-wL)*MG*up)""",
"""        if j in LEGSET['left']: m += np.cross(copL - o, wL*GRF)
        if j in LEGSET['right']: m += np.cross(copR - o, (1-wL)*GRF)""")
    src = src.replace("""    copL = sL + d; copR = sR + d
    tau = {}""", """    copL = sL + d; copR = sR + d
    GRF = MG*up if acc_p is None else MG*up + fk.TOTAL_MASS*np.array(acc_p, float)
    tau = {}""")
    open('walk.py','w').write(src)

gait = r'''
import os, sys, math, json, numpy as np
sys.path.insert(0, os.getcwd())
from scipy.linalg import solve_banded
import walk, fk
from robot_sdk import robot
DT = 0.02

def lipm_bvp(p, c0, cN, omega, dt=DT):
    N = len(p); a = (omega*dt)**2; n = N-2
    ab = np.zeros((3, n)); ab[0,1:] = 1.0; ab[1,:] = -(2+a); ab[2,:-1] = 1.0
    rhs = -a*np.array(p[1:-1], float)
    rhs[0] -= c0; rhs[-1] -= cN
    return np.concatenate([[c0], solve_banded((1,1), ab, rhs), [cN]])

def build_plan(FL0, FR0, steps, T_ss=0.8, T_ds=0.6, T_init=1.5, T_end=2.0, h=0.04, zoff=(0.0,0.0), c0=None, omega=3.19, Tfirst=None):
    F = {'L': np.array(FL0, float), 'R': np.array(FR0, float)}
    P = []; FLs = []; FRs = []; zL = []; zR = []; sup = []
    def mid(): return (F['L'] + F['R'])/2
    cur = mid().copy()
    def push(p, sp, zl=0.0, zr=0.0, fl=None, fr=None):
        P.append(np.array(p)); FLs.append(F['L'].copy() if fl is None else fl); FRs.append(F['R'].copy() if fr is None else fr)
        zL.append(zl); zR.append(zr); sup.append(sp)
    for i in range(int(round(T_init/DT))): push(cur, 'D')
    for si, (side, tgt) in enumerate(steps):
        st = 'L' if side == 'right' else 'R'; sw = 'R' if side == 'right' else 'L'
        nds = int(round(((Tfirst if (si == 0 and Tfirst) else T_ds))/DT))
        a = cur.copy(); b = F[st].copy()
        for i in range(nds):
            push(a + (b-a)*walk.smooth((i+1)/nds), 'D')
        cur = b.copy()
        nss = int(round(T_ss/DT)); start = F[sw].copy(); end = np.array(tgt, float)
        for i in range(nss):
            s = (i+1)/nss
            xy = start + (end-start)*walk.smooth((s-0.15)/0.7)
            z = h*(1-math.cos(2*math.pi*s))/2
            fl = F['L'].copy(); fr = F['R'].copy()
            if sw == 'L': fl = xy; push(cur, st, zl=z, fl=fl)
            else: fr = xy; push(cur, st, zr=z, fr=fr)
        F[sw] = end.copy()
    nds = int(round(T_ds/DT)); a = cur.copy(); b = mid()
    for i in range(nds): push(a + (b-a)*walk.smooth((i+1)/nds), 'D')
    for i in range(int(round(T_end/DT))): push(b, 'D')
    P = np.array(P)
    if c0 is None: c0 = P[0]
    C = np.stack([lipm_bvp(P[:,k], c0[k], P[-1,k], omega) for k in range(2)], 1)
    V = np.gradient(C, DT, axis=0); A = np.gradient(V, DT, axis=0)
    return dict(P=P, C=C, V=V, A=A, FL=np.array(FLs), FR=np.array(FRs), zL=np.array(zL), zR=np.array(zR), sup=sup)

def check_ik(S, plan, Pz):
    S2 = json.loads(json.dumps(S)); worst = 0; kmin = 9; kmax = -9
    qfull = {j: 0.0 for j in robot.JOINTS}; qfull.update(S2['upper'])
    for k in range(len(plan['sup'])):
        qt, e = walk.solve_pose(S2, plan['C'][k], Pz, plan['FL'][k], plan['FR'][k], plan['zL'][k], plan['zR'][k], S2['psiL'], S2['psiR'], qfull)
        worst = max(worst, e); kmin = min(kmin, qt['left_knee_joint'], qt['right_knee_joint']); kmax = max(kmax, qt['left_knee_joint'], qt['right_knee_joint'])
    return worst, kmin, kmax

class Gait:
    def __init__(self, W, plan, Pz, K=2.0, ki=0.3, omega=3.19):
        self.W = W; self.plan = plan; self.Pz = Pz; self.K = K; self.ki = ki; self.omega = omega
        self.prev_c = None; self.v = np.zeros(2); self.cur_gain = None
    def tick(self, k):
        W = self.W; S = W.S; o = W.o; pl = self.plan
        q, Rimu, Rl, yaw = walk.measure(o)
        sup = pl['sup'][k]; FL = pl['FL'][k]; FR = pl['FR'][k]
        g = None if sup == 'D' else ('right' if sup == 'L' else 'left')
        if g != self.cur_gain:
            walk.set_gains(swing=g); self.cur_gain = g
        p = pl['P'][k]
        if sup == 'L': wL = 1.0
        elif sup == 'R': wL = 0.0
        else:
            a = np.array(FL); b = np.array(FR); t = (p-b)@(a-b)/max(1e-9,(a-b)@(a-b)); wL = float(np.clip(t,0,1))
        tau0, ctot, sL, sR, T = walk.ff_torques(q, Rimu, wL)
        cL = FL + (Rl @ (ctot - sL))[:2]; cR = FR + (Rl @ (ctot - sR))[:2]
        cmeas = wL*cL + (1-wL)*cR
        if self.prev_c is not None:
            self.v = 0.5*self.v + 0.5*(cmeas - self.prev_c)/DT
        self.prev_c = cmeas.copy()
        xi_m = cmeas + self.v/self.omega
        xi_d = pl['C'][k] + pl['V'][k]/self.omega
        dp = self.K*(xi_m - xi_d)
        dp[0] = np.clip(dp[0], -0.04, 0.04); dp[1] = np.clip(dp[1], -0.02, 0.02)
        pc = p + dp
        base = wL*FL + (1-wL)*FR
        d = pc - base
        acc = np.array([pl['A'][k][0], pl['A'][k][1], 0.0])
        tau, ctot, sL, sR, T = walk.ff_torques(q, Rimu, wL, d_override=Rl.T @ np.array([d[0], d[1], 0.0]), acc_p=Rl.T @ acc)
        off = np.array(S['off']) + self.ki*(pl['C'][k] - cmeas)*DT
        off = np.clip(off, -0.03, 0.03); S['off'] = [float(off[0]), float(off[1])]
        qfull = dict(q); qfull.update(S['upper'])
        qt, ikerr = walk.solve_pose(S, pl['C'][k] + off, self.Pz, FL, FR, pl['zL'][k], pl['zR'][k], S['psiL'], S['psiR'], qfull)
        cmd = {j: qt[j] for j in walk.BODY}
        robot.command(q=cmd, tau=tau)
        W.o = o2 = robot.step(1)
        f = o2['foot']
        rec = dict(t=o2['time'], k=k, sup=sup, c=pl['C'][k].tolist(), cm=cmeas.tolist(), v=self.v.tolist(), dp=dp.tolist(), p=p.tolist(),
                   roll=o2['imu']['roll'], pitch=o2['imu']['pitch'], FLf=f['left']['force_N'], FRf=f['right']['force_N'],
                   copL=f['left']['cop_xy_in_sole'], copR=f['right']['cop_xy_in_sole'], odo=[o2['odometry']['x'], o2['odometry']['y'], o2['odometry']['yaw']], off=S['off'])
        W.log.append(rec)
        if abs(rec['roll']) > 0.35 or abs(rec['pitch']) > 0.35: W.aborted = True
        return rec
    def run(self, k0=0, k1=None, verbose=10):
        k1 = len(self.plan['sup']) if k1 is None else k1
        for k in range(k0, k1):
            r = self.tick(k)
            if verbose and (k % verbose == 0 or r['sup'] != self.plan['sup'][max(0,k-1)]):
                cl = r['copL']; cr = r['copR']
                print(f"t={r['t']:.2f} k={k} {r['sup']} c=({r['c'][0]:+.3f},{r['c'][1]:+.3f}) cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f}) v=({r['v'][0]:+.2f},{r['v'][1]:+.2f}) dp=({r['dp'][0]:+.3f},{r['dp'][1]:+.3f}) r={r['roll']:+.3f} p={r['pitch']:+.3f} F=({r['FLf']:.0f},{r['FRf']:.0f}) copL={None if cl is None else [round(x,3) for x in cl]} copR={None if cr is None else [round(x,3) for x in cr]} odo=({r['odo'][0]:.3f},{r['odo'][1]:.3f})")
            if self.W.aborted:
                print("ABORT at", k); return False
        return True
'''
open('gait.py','w').write(gait)
import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
# straight-leg reach
qz = {j: 0.0 for j in robot.JOINTS}
print("straight leg sole z", fk.leg_fk('left', [0,0,0,0,0,0])[1])
S = json.load(open('state.json'))
S0 = dict(FL=[0.012529835202867733, 0.10435978556702233], FR=[0.011810468528031241, -0.10381308883009213], psiL=0.1235728217523154, psiR=-0.1235728217523154)
S.update(S0); S['off'] = [0.0,0.0]; S['qL'] = [-0.25,0,0,0.5,0,-0.25]; S['qR'] = [-0.25,0,0,0.5,0,-0.25]
S['upper'] = {k: v for k, v in S['upper'].items()}
for k in S['upper']: S['upper'][k] = 0.0
S['upper'].update(walk.UPPER0)
json.dump(S, open('S_init.json','w'))
FL = np.array(S['FL']); FR = np.array(S['FR'])
for Pz in (0.99, 0.97, 0.96):
    for (tss, tds) in ((0.8, 0.6),):
        steps = [('right', FR), ('left', FL), ('right', FR), ('left', FL)]
        plan = gait.build_plan(FL, FR, steps, T_ss=tss, T_ds=tds)
        C = plan['C']; P = plan['P']
        # lateral margin: CoM y relative to stance foot during SS
        marg = []
        for k, s in enumerate(plan['sup']):
            if s == 'L': marg.append(FL[1] - C[k,1])
            if s == 'R': marg.append(C[k,1] - FR[1])
        print("in-place Pz", Pz, "Tss", tss, "Tds", tds, "min CoM inside-stance margin", round(min(marg),3), "max", round(max(marg),3), "max|A|", np.round(np.abs(plan['A']).max(0),3), "vmax", np.round(np.abs(plan['V']).max(0),3))
    # forward walk plan
    xs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]
    steps = []
    for i, x in enumerate(xs):
        if i % 2 == 0: steps.append(('right', FR + [x, 0]))
        else: steps.append(('left', FL + [x, 0]))
    plan = gait.build_plan(FL, FR, steps, T_ss=0.8, T_ds=0.6)
    w, kmin, kmax = gait.check_ik(S, plan, Pz)
    print("walk Pz", Pz, "ik worst", w, "knee range", round(kmin,3), round(kmax,3), "N", len(plan['sup']), "maxA", np.round(np.abs(plan['A']).max(0),3))

