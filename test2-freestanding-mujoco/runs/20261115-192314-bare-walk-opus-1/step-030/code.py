g = open('gait.py').read()
if 'admittance' not in g:
    old = """    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)]
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.mj((i+1)/n)) for i in range(n)]; zr = [zcR*(1-walk.mj((i+1)/n)) for i in range(n)]
    pl = seg_plan(W, cl, ['D']*n, [F['L']]*n, [F['R']]*n, zl, zr)
    ok, _ = run_seg(W, Pz, pl, verbose)
    S['zcL'] = 0.0; S['zcR'] = 0.0
    if not ok: return False"""
    new = """    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)]
    zo = {'L': S.get('zcL', 0.0), 'R': S.get('zcR', 0.0)}
    pl = seg_plan(W, cl, ['D']*n, [F['L']]*n, [F['R']]*n, [zo['L']]*n, [zo['R']]*n)
    # admittance on the stance-to-be foot (st): make its vertical load follow the plan
    G = Gait(W, pl, Pz, K=0.0, ki=0.5, Gr=2.0, Gp=1.5)
    stname = 'left' if st == 'L' else 'right'
    a = F['L'] - F['R'] if st == 'L' else F['R'] - F['L']
    base = F['R'] if st == 'L' else F['L']
    ok = True
    for k in range(n):
        t = float(np.clip((pl['C'][k] - base) @ a / (a @ a), 0, 1))
        Ft = max(60.0, t*walk.MG) if t < 0.97 else t*walk.MG
        Fm = W.o['foot'][stname]['force_N']
        if t < 0.9:
            zo[st] = float(np.clip(zo[st] - 1.0e-6*(Ft - Fm), -0.02, 0.01))
        pl['z'+st][k:] = zo[st]
        r = G.tick(k); W.S['c'] = pl['C'][k].tolist()
        if verbose and k % verbose == 0:
            print(f"  shift k={k} t={r['t']:.2f} Ft={Ft:.0f} Fm={Fm:.0f} z{st}={zo[st]:+.4f} c=({r['c'][0]:+.3f},{r['c'][1]:+.3f}) cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f}) r={r['roll']:+.3f} p={r['pitch']:+.3f} F=({r['FLf']:.0f},{r['FRf']:.0f})")
        if W.aborted: return False
    S['zcL'] = zo['L']; S['zcR'] = zo['R']"""
    assert old in g; g = g.replace(old, new)
    # settle / swing / land should use the current z offsets
    old = """    n = 125
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)"""
    new = """    n = 125
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, [S['zcL']]*n, [S['zcR']]*n)"""
    assert old in g; g = g.replace(old, new)
    old = """        z = h*(1-math.cos(2*math.pi*s))/2
        if sw == 'L': FLl.append(xy); FRl.append(F['R']); zLl.append(z); zRl.append(0.0)
        else: FRl.append(xy); FLl.append(F['L']); zRl.append(z); zLl.append(0.0)"""
    new = """        z = h*(1-math.cos(2*math.pi*s))/2 + S['zc'+sw]*(1-walk.mj(s/0.5))
        zst = S['zc'+st]
        if sw == 'L': FLl.append(xy); FRl.append(F['R']); zLl.append(z); zRl.append(zst)
        else: FRl.append(xy); FLl.append(F['L']); zRl.append(z); zLl.append(zst)"""
    assert old in g; g = g.replace(old, new)
    old = """    n = 75
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)"""
    new = """    n = 75
    pl = seg_plan(W, [c1]*n, [st]*n, [F['L']]*n, [F['R']]*n, [S['zcL']]*n, [S['zcR']]*n)
    pl['z'+sw][:] = 0.0"""
    assert old in g; g = g.replace(old, new)
    old = """        if verbose and k % 5 == 0:
            print(f"  land k={k} z={zc:+.4f} Fsw={fsw:.0f} roll={r['roll']:+.4f} cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f})")
        if W.aborted: return False
        if kc is not None and k - kc >= 3: break"""
    new = """        if verbose and k % 5 == 0:
            print(f"  land k={k} z={zc:+.4f} Fsw={fsw:.0f} roll={r['roll']:+.4f} cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f})")
        if W.aborted: return False
        if kc is not None and k - kc >= 3: break
    # press gently until the new foot carries ~60 N
    for k2 in range(k+1, n):
        fsw = W.o['foot'][swname]['force_N']
        if fsw >= 55: break
        zc = float(np.clip(zc - 1.0e-6*(60.0 - fsw), -0.025, 0.01))
        pl['z'+sw][k2:] = zc
        r = G.tick(k2)
        if W.aborted: return False"""
    assert old in g; g = g.replace(old, new)
    # qs_center: admittance on both feet toward equal split is skipped; use offsets as planned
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
S['c'] = mid; S['zcL'] = 0.0; S['zcR'] = 0.0
h0 = S['Pz']
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), list(FL0), list(FR0), 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 1.5, lambda s: (mid, Pz, list(FL0), list(FR0), 0.0, 0.0, 'D'))
S['c'] = mid
print("stand ok", ok)
width = FL0[1] - FR0[1]
done = 0
for side, x in [('right', 0.2), ('left', 0.4), ('right', 0.6)]:
    if not ok: break
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=25)
    print("step ok", ok, "odo", W.o['odometry'], "zc", W.S['zcL'], W.S['zcR'])
    if ok:
        done += 1
        S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist(); S2['done'] = done
        json.dump(S2, open('state_walk.json','w'))
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=25); print("recovered", ok2)
W.save()
print("steps done", done, "aborted", W.aborted)

