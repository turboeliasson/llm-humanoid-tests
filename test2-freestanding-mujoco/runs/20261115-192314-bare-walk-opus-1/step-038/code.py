g = open('gait.py').read()
# 1) feedback: full theta, roll scaled by diagonality in DS
old_start = g.index("        if not hasattr(W, 'sfull'): W.sfull = 1.0")
old_end = g.index("        robot.command(q=cmd, tau=tau)", old_start)
new_block = """        if not hasattr(W, 'sfull'): W.sfull = 1.0
        fmax = max(Fl_, Fr_)/ft_
        _st = float(np.clip((fmax - 0.75)/0.2, 0, 1))
        W.sfull = _st if _st > W.sfull else W.sfull + max(_st - W.sfull, -0.04)
        u = np.array(FR, float) - np.array(FL, float); u = u/max(1e-6, np.linalg.norm(u))
        rscale = W.sfull + (1 - W.sfull)*abs(u[0])
        th = np.array([rl + self.Dr*gy[0], pt + self.Dr*gy[1]])
        for s, w in (('left', Fl_/ft_), ('right', Fr_/ft_)):
            gt = float(np.clip((w - 0.15)/0.2, 0, 1))
            W.gate[s] += float(np.clip(gt - W.gate[s], -0.04, 0.04))
            gs = W.gate[s]
            cmd[f'{s}_ankle_roll_joint'] += gs*self.Gr*th[0]*rscale
            cmd[f'{s}_ankle_pitch_joint'] += gs*self.Gp*th[1]
"""
g = g[:old_start] + new_block + g[old_end:]
g = g.replace("Gp=0.5, Dr=0.2):", "Gp=0.5, Dr=0.1):")
# 2) remove creep
old = """    c0 = np.array(S['c']); c1 = F[st] + np.array([cx, sgn*cin]); c1p = F[st] + np.array([cx, sgn*0.02])
    n = int(round(T_shift/DT)); na = 60
    cl = [c0 + (c1p-c0)*walk.mj((i+1)/n) for i in range(n)] + [c1p + (c1-c1p)*walk.mj((i+1)/na) for i in range(na)]
    n = n + na"""
new = """    c0 = np.array(S['c']); c1 = F[st] + np.array([cx, sgn*cin])
    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)]"""
assert old in g; g = g.replace(old, new)
g = g.replace("h=0.035, cx=-0.025, cin=0.008,", "h=0.035, cx=-0.025, cin=0.006,")
# 3) qs_center with press-only admittance on the lighter foot
old_c = g[g.index("def qs_center("):]
new_c = '''def qs_center(W, Pz, T=3.0, hold=1.0, cx=-0.02, verbose=10):
    S = W.S
    F = {'L': np.array(S['FL']), 'R': np.array(S['FR'])}
    c0 = np.array(S['c']); c1 = (F['L'] + F['R'])/2 + np.array([cx, 0.0])
    n = int(round(T/DT)); m = int(round(hold/DT))
    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)] + [c1]*m
    zo = {'L': S.get('zcL', 0.0), 'R': S.get('zcR', 0.0)}
    pl = seg_plan(W, cl, ['D']*(n+m), [F['L']]*(n+m), [F['R']]*(n+m), [zo['L']]*(n+m), [zo['R']]*(n+m))
    lt = 'L' if W.o['foot']['left']['force_N'] < W.o['foot']['right']['force_N'] else 'R'
    ltname = 'left' if lt == 'L' else 'right'
    a = (F['L'] - F['R']) if lt == 'L' else (F['R'] - F['L']); base = F['R'] if lt == 'L' else F['L']
    G = Gait(W, pl, Pz, K=0.0, ki=0.5, Gr=2.0, Gp=1.5)
    for k in range(n+m):
        t = float(np.clip((pl['C'][k] - base) @ a / (a @ a), 0, 1))
        Ft = max(60.0, t*walk.MG); Fm = W.o['foot'][ltname]['force_N']
        if k < n and Fm < Ft:
            zo[lt] = float(np.clip(zo[lt] - 1.0e-6*(Ft - Fm), -0.02, 0.01))
        pl['z'+lt][k:] = zo[lt]
        r = G.tick(k); W.S['c'] = pl['C'][k].tolist()
        if verbose and k % verbose == 0:
            print(f"  center k={k} t={r['t']:.2f} Ft={Ft:.0f} Fm={Fm:.0f} c=({r['c'][0]:+.3f},{r['c'][1]:+.3f}) cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f}) r={r['roll']:+.3f} p={r['pitch']:+.3f} F=({r['FLf']:.0f},{r['FRf']:.0f}) odo=({r['odo'][0]:.3f},{r['odo'][1]:.3f},{r['odo'][2]:.3f})")
        if W.aborted: return False
    S['zcL'] = zo['L']; S['zcR'] = zo['R']
    return True
'''
g = g.replace(old_c, new_c)
open('gait.py','w').write(g)
import importlib, os, sys
sys.path.insert(0, os.getcwd())
import gait  # syntax check
assert "rscale" in g and "cin=0.006" in g and "Dr=0.1):" in g

import json, numpy as np
import walk, fk
from robot_sdk import robot
Pz = 0.97
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
W = walk.Walker(S, verbose=200, ki=0.5)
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
for side, x in [('right', 0.15), ('left', 0.30), ('right', 0.45), ('left', 0.60)]:
    if not ok: break
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=50)
    print("step ok", ok, "odo", W.o['odometry'])
    if ok:
        done += 1
        S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done
        json.dump(S2, open('state_walk.json','w'))
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=50); print("recovered", ok2)
    S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done; S2['centered'] = True
    json.dump(S2, open('state_walk.json','w'))
W.save()
print("steps done", done, "aborted", W.aborted, "odo", W.o['odometry'])

