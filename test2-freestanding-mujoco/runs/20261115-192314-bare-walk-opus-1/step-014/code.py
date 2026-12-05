import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
Pz = 0.97
S = json.load(open('S_init.json'))
FL = np.array(S['FL']); FR = np.array(S['FR'])
best = None
for tss, tds in ((0.7, 0.4), (0.7, 0.5), (0.8, 0.5), (0.8, 0.6)):
    steps = [('right', FR), ('left', FL), ('right', FR), ('left', FL)]
    plan = gait.build_plan(FL, FR, steps, T_ss=tss, T_ds=tds, Tfirst=0.8)
    C = plan['C']; marg = []
    for k, s in enumerate(plan['sup']):
        if s == 'L': marg.append(FL[1] - C[k,1])
        if s == 'R': marg.append(C[k,1] - FR[1])
    print(tss, tds, "margin min", round(min(marg),3), "max", round(max(marg),3), "vmax", np.round(np.abs(plan['V']).max(0),3))
    if best is None and min(marg) >= 0.025: best = (tss, tds)
if best is None: best = (0.8, 0.5)
print("chosen", best)
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
S['upper'] = json.load(open('S_init.json'))['upper'] if False else S['upper']
W = walk.Walker(S, verbose=50, ki=0.5)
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
    plan = gait.build_plan(FL, FR, steps, T_ss=best[0], T_ds=best[1], Tfirst=0.8, T_init=0.5, c0=c0)
    G = gait.Gait(W, plan, Pz, K=2.0, ki=0.3)
    ok = G.run(verbose=5)
    print("gait ok", ok)
if ok:
    W.verbose = 25
    S['c'] = mid
    ok = walk.run(W, 2.0, lambda s: (mid, Pz, list(FL), list(FR), 0.0, 0.0, 'D'))
print("final ok", ok, "odo", W.o['odometry'])
W.save()

