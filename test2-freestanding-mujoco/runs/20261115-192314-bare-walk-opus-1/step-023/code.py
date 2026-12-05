g = open('gait.py').read()
old = """        for s, w in (('left', wL), ('right', 1-wL)):
            gs = float(np.clip((w - 0.7)/0.3, 0, 1))"""
new = """        Fl_ = o['foot']['left']['force_N']; Fr_ = o['foot']['right']['force_N']; ft_ = max(Fl_ + Fr_, 1.0)
        for s, w in (('left', Fl_/ft_), ('right', Fr_/ft_)):
            gs = float(np.clip((w - 0.75)/0.2, 0, 1))"""
assert old in g
g = g.replace(old, new)
# new swing/land in qs_step
old_sw = """        z = h*(1-math.cos(2*math.pi*s))/2 - 0.003*walk.smooth((s-0.7)/0.3)"""
assert old_sw in g
g = g.replace(old_sw, """        z = h*(1-math.cos(2*math.pi*s))/2""")
old_land = """    n = int(round(T_land/DT))
    zl = [(-0.003 if sw == 'L' else 0.0)]*n; zr = [(-0.003 if sw == 'R' else 0.0)]*n
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, zl, zr)
    ok, _ = run_seg(W, Pz, pl, verbose)
    S['FL'] = F['L'].tolist(); S['FR'] = F['R'].tolist()"""
new_land = """    n = 75
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)
    G = Gait(W, pl, Pz, K=0.0, ki=0.5)
    swname = 'left' if sw == 'L' else 'right'
    zc = 0.0; kc = None; ok = True
    for k in range(n):
        fsw = W.o['foot'][swname]['force_N']
        if kc is None:
            if fsw > 60: kc = k
            else: zc = max(zc - 0.0006, -0.025)
        pl['z'+sw][k:] = zc
        r = G.tick(k)
        if verbose and k % 5 == 0:
            print(f"  land k={k} z={zc:+.4f} Fsw={fsw:.0f} roll={r['roll']:+.4f} cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f})")
        if W.aborted: return False
        if kc is not None and k - kc >= 10: break
    S['zc'+sw] = zc; S['zc'+st] = S.get('zc'+st, 0.0)
    S['FL'] = F['L'].tolist(); S['FR'] = F['R'].tolist()"""
assert old_land in g
g = g.replace(old_land, new_land)
# shift: ramp z contact offsets back to zero
old_shift = """    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)]
    pl = seg_plan(W, cl, ['D']*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)
    ok, _ = run_seg(W, Pz, pl, verbose)
    if not ok: return False
    # settle"""
new_shift = """    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)]
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.smooth((i+1)/n)) for i in range(n)]; zr = [zcR*(1-walk.smooth((i+1)/n)) for i in range(n)]
    pl = seg_plan(W, cl, ['D']*n, [F['L']]*n, [F['R']]*n, zl, zr)
    ok, _ = run_seg(W, Pz, pl, verbose)
    S['zcL'] = 0.0; S['zcR'] = 0.0
    if not ok: return False
    # settle"""
assert old_shift in g
g = g.replace(old_shift, new_shift)
old_c = """    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)] + [c1]*m
    pl = seg_plan(W, cl, ['D']*(n+m), [F['L']]*(n+m), [F['R']]*(n+m), [0.0]*(n+m), [0.0]*(n+m))"""
new_c = """    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)] + [c1]*m
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.smooth((i+1)/n)) for i in range(n)] + [0.0]*m; zr = [zcR*(1-walk.smooth((i+1)/n)) for i in range(n)] + [0.0]*m
    pl = seg_plan(W, cl, ['D']*(n+m), [F['L']]*(n+m), [F['R']]*(n+m), zl, zr)
    S['zcL'] = 0.0; S['zcR'] = 0.0"""
assert old_c in g
g = g.replace(old_c, new_c)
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
if ok:
    ok = gait.qs_step(W, Pz, 'right', FR0, verbose=20)
    print("step1 ok", ok)
if ok:
    ok = gait.qs_step(W, Pz, 'left', np.array(W.S['FR']) + (FL0 - FR0), verbose=20)
    print("step2 ok", ok)
if ok:
    ok = gait.qs_center(W, Pz, verbose=25)
print("final ok", ok, "odo", W.o['odometry'])
W.save()
if ok: json.dump(W.S, open('state_ok.json','w'))

