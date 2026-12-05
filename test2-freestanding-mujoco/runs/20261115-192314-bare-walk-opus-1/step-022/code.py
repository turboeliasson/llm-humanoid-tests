g = open('gait.py').read()
if 'def qs_step' not in g:
    g += r'''

def seg_plan(W, c_list, sup_list, FL_list, FR_list, zL_list, zR_list):
    C = np.array(c_list, float)
    V = np.gradient(C, DT, axis=0) if len(C) > 2 else np.zeros_like(C)
    A = np.gradient(V, DT, axis=0) if len(C) > 2 else np.zeros_like(C)
    return dict(P=C.copy(), C=C, V=V, A=A, FL=np.array(FL_list, float), FR=np.array(FR_list, float), zL=np.array(zL_list), zR=np.array(zR_list), sup=list(sup_list))

def run_seg(W, Pz, pl, verbose=10, Gr=2.0, Gp=0.5, stop=None):
    G = Gait(W, pl, Pz, K=0.0, ki=0.5, Gr=Gr, Gp=Gp)
    for k in range(len(pl['sup'])):
        r = G.tick(k)
        W.S['c'] = pl['C'][k].tolist()
        if verbose and k % verbose == 0:
            cl = r['copL']; cr = r['copR']
            print(f"t={r['t']:.2f} {r['sup']} c=({r['c'][0]:+.3f},{r['c'][1]:+.3f}) cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f}) v=({r['v'][0]:+.2f},{r['v'][1]:+.2f}) r={r['roll']:+.3f} p={r['pitch']:+.3f} F=({r['FLf']:.0f},{r['FRf']:.0f}) copL={None if cl is None else [round(x,3) for x in cl]} copR={None if cr is None else [round(x,3) for x in cr]} odo=({r['odo'][0]:.3f},{r['odo'][1]:.3f},{r['odo'][2]:.3f})")
        if W.aborted:
            print("ABORT", r['t']); return False, k
        if stop is not None and stop(k, r): return True, k
    return True, len(pl['sup'])

def reanchor(W, stance):
    S = W.S
    vL, vR, yL, yR = walk.rel_feet(W.o)
    d = (vR - vL)[:2]
    if stance == 'L':
        newR = np.array(S['FL']) + d
        print(f"reanchor R: planned {np.round(S['FR'],4)} measured {np.round(newR,4)} yawR {yR:.3f} (plan {S['psiR']:.3f})")
        S['FR'] = newR.tolist()
    else:
        newL = np.array(S['FR']) - d
        print(f"reanchor L: planned {np.round(S['FL'],4)} measured {np.round(newL,4)} yawL {yL:.3f} (plan {S['psiL']:.3f})")
        S['FL'] = newL.tolist()

def qs_step(W, Pz, side, target, T_shift=2.0, T_swing=1.6, T_land=0.4, h=0.035, cx=0.005, cin=0.004, verbose=10):
    S = W.S
    st = 'L' if side == 'right' else 'R'; sw = 'R' if side == 'right' else 'L'
    sgn = -1.0 if st == 'L' else 1.0
    F = {'L': np.array(S['FL']), 'R': np.array(S['FR'])}
    c0 = np.array(S['c']); c1 = F[st] + np.array([cx, sgn*cin])
    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)]
    pl = seg_plan(W, cl, ['D']*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)
    ok, _ = run_seg(W, Pz, pl, verbose)
    if not ok: return False
    # settle: hold single support until CoM settled
    n = 125
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)
    def stop(k, r):
        e = np.array(r['cm']) - c1
        return k >= 25 and abs(e[1]) < 0.006 and abs(e[0]) < 0.012 and abs(r['v'][1]) < 0.02 and abs(r['roll']) < 0.01
    ok, k = run_seg(W, Pz, pl, verbose, stop=stop)
    r = W.log[-1]
    print(f"settled after {k} ticks: cm-c1=({r['cm'][0]-c1[0]:+.4f},{r['cm'][1]-c1[1]:+.4f}) roll={r['roll']:+.4f} F=({r['FLf']:.0f},{r['FRf']:.0f})")
    if not ok: return False
    if k >= n:
        print("did not settle; aborting step"); return False
    # swing
    n = int(round(T_swing/DT)); start = F[sw].copy(); end = np.array(target, float)
    FLl = []; FRl = []; zLl = []; zRl = []
    for i in range(n):
        s = (i+1)/n
        xy = start + (end-start)*walk.smooth((s-0.2)/0.6)
        z = h*(1-math.cos(2*math.pi*s))/2 - 0.003*walk.smooth((s-0.7)/0.3)
        if sw == 'L': FLl.append(xy); FRl.append(F['R']); zLl.append(z); zRl.append(0.0)
        else: FRl.append(xy); FLl.append(F['L']); zRl.append(z); zLl.append(0.0)
    pl = seg_plan(W, [c1]*n, [st]*n, FLl, FRl, zLl, zRl)
    ok, _ = run_seg(W, Pz, pl, verbose)
    if not ok: return False
    F[sw] = end
    n = int(round(T_land/DT))
    zl = [(-0.003 if sw == 'L' else 0.0)]*n; zr = [(-0.003 if sw == 'R' else 0.0)]*n
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, zl, zr)
    ok, _ = run_seg(W, Pz, pl, verbose)
    S['FL'] = F['L'].tolist(); S['FR'] = F['R'].tolist()
    f = W.o['foot']; print(f"landed: F=({f['left']['force_N']:.0f},{f['right']['force_N']:.0f})")
    reanchor(W, st)
    return ok

def qs_center(W, Pz, T=2.0, hold=1.0, cx=0.005, verbose=10):
    S = W.S
    F = {'L': np.array(S['FL']), 'R': np.array(S['FR'])}
    c0 = np.array(S['c']); c1 = (F['L'] + F['R'])/2 + np.array([cx, 0.0])
    n = int(round(T/DT)); m = int(round(hold/DT))
    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)] + [c1]*m
    pl = seg_plan(W, cl, ['D']*(n+m), [F['L']]*(n+m), [F['R']]*(n+m), [0.0]*(n+m), [0.0]*(n+m))
    ok, _ = run_seg(W, Pz, pl, verbose)
    return ok
'''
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
W = walk.Walker(S, verbose=100, ki=0.5)
W.tc = walk.TiltComp(gain=0.0)
W.blend = ({j: q[j] for j in walk.BODY}, 1.5)
FL0 = np.array(S['FL']); FR0 = np.array(S['FR'])
mid = [(FL0[0]+FR0[0])/2 + 0.005, (FL0[1]+FR0[1])/2]
S['c'] = mid
h0 = S['Pz']
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), list(FL0), list(FR0), 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 1.5, lambda s: (mid, Pz, list(FL0), list(FR0), 0.0, 0.0, 'D'))
S['c'] = mid
print("stand ok", ok)
json.dump({'FL0': FL0.tolist(), 'FR0': FR0.tolist()}, open('feet0.json','w'))
if ok:
    ok = gait.qs_step(W, Pz, 'right', FR0, verbose=15)
    print("step1 ok", ok)
if ok:
    ok = gait.qs_step(W, Pz, 'left', np.array(W.S['FR']) + (FL0 - FR0), verbose=15)
    print("step2 ok", ok)
if ok:
    ok = gait.qs_center(W, Pz, verbose=25)
print("final ok", ok, "odo", W.o['odometry'])
W.save()
if ok: json.dump(W.S, open('state_ok.json','w'))

