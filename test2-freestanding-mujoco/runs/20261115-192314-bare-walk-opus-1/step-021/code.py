g = open('gait.py').read()
if 'def build_qs_plan' not in g:
    g += r'''

def build_qs_plan(FL0, FR0, steps, c0, T_shift=2.0, T_settle=0.6, T_swing=1.6, T_land=0.4, T_end=1.5, h=0.035, cx=0.005, cin=0.0):
    F = {'L': np.array(FL0, float), 'R': np.array(FR0, float)}
    C = []; FLs = []; FRs = []; zL = []; zR = []; sup = []
    def push(c, sp, zl=0.0, zr=0.0, fl=None, fr=None):
        C.append(np.array(c, float)); FLs.append(F['L'].copy() if fl is None else np.array(fl)); FRs.append(F['R'].copy() if fr is None else np.array(fr))
        zL.append(zl); zR.append(zr); sup.append(sp)
    cur = np.array(c0, float)
    for side, tgt in steps:
        st = 'L' if side == 'right' else 'R'; sw = 'R' if side == 'right' else 'L'
        sgn = -1.0 if st == 'L' else 1.0
        tgtc = F[st] + np.array([cx, sgn*cin])
        n = int(round(T_shift/DT))
        for i in range(n): push(cur + (tgtc-cur)*walk.smooth((i+1)/n), 'D')
        cur = tgtc.copy()
        for i in range(int(round(T_settle/DT))): push(cur, st)
        n = int(round(T_swing/DT)); start = F[sw].copy(); end = np.array(tgt, float)
        for i in range(n):
            s = (i+1)/n
            xy = start + (end-start)*walk.smooth((s-0.2)/0.6)
            z = h*(1-math.cos(2*math.pi*s))/2
            if sw == 'L': push(cur, st, zl=z, fl=xy)
            else: push(cur, st, zr=z, fr=xy)
        F[sw] = end.copy()
        for i in range(int(round(T_land/DT))): push(cur, st)
    mid = (F['L'] + F['R'])/2 + np.array([cx, 0.0])
    n = int(round(T_shift/DT))
    for i in range(n): push(cur + (mid-cur)*walk.smooth((i+1)/n), 'D')
    for i in range(int(round(T_end/DT))): push(mid, 'D')
    C = np.array(C)
    V = np.gradient(C, DT, axis=0); A = np.gradient(V, DT, axis=0)
    return dict(P=C.copy(), C=C, V=V, A=A, FL=np.array(FLs), FR=np.array(FRs), zL=np.array(zL), zR=np.array(zR), sup=sup, Fend=(F['L'].tolist(), F['R'].tolist()))
'''
    open('gait.py','w').write(g)

import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import importlib, gait, walk, fk
from robot_sdk import robot
Pz = 0.97
S0 = json.load(open('S_init.json'))
FL = np.array(S0['FL']); FR = np.array(S0['FR'])
# offline IK check of forward QS plan
xs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]
steps_fwd = [('right', FR + [x, 0]) if i % 2 == 0 else ('left', FL + [x, 0]) for i, x in enumerate(xs)]
pf = gait.build_qs_plan(FL, FR, steps_fwd, (FL+FR)/2 + [0.005, 0])
w, kmin, kmax = gait.check_ik(S0, pf, Pz)
print("QS forward plan: N", len(pf['sup']), "dur", len(pf['sup'])*0.02, "ik worst", w, "knee", round(kmin,3), round(kmax,3))

robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
W = walk.Walker(S, verbose=50, ki=0.5)
W.tc = walk.TiltComp(gain=0.0)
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
    steps = [('right', FR), ('left', FL)]
    plan = gait.build_qs_plan(FL, FR, steps, c0)
    G = gait.Gait(W, plan, Pz, K=0.0, ki=0.5, Gr=2.0, Gp=0.5)
    ok = G.run(verbose=8)
    print("gait ok", ok)
print("final ok", ok, "odo", W.o['odometry'])
W.save()
if ok: json.dump(S, open('state_ok.json','w'))

