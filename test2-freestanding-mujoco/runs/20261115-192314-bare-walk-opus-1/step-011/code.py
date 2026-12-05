add = r'''

def run(W, dur, fn):
    n = max(1, int(round(dur/0.02)))
    for i in range(n):
        if W.aborted: return False
        args = fn((i+1)/n)
        W.S['c'] = [float(args[0][0]), float(args[0][1])]
        W.tick(*args)
    return not W.aborted

def rel_feet(o):
    q, Rimu, Rl, yaw = measure(o)
    T = fk.fk_all(q)
    pL, RL = fk.point('left_sole', T); pR, RR = fk.point('right_sole', T)
    vL = Rl @ pL; vR = Rl @ pR
    yL = math.atan2((Rl@RL)[1,0], (Rl@RL)[0,0]); yR = math.atan2((Rl@RR)[1,0], (Rl@RR)[0,0])
    return vL, vR, yL, yR

def do_step(W, swing, target_xy, Pz, t_shift=2.5, t_hold=0.6, t_swing=2.0, h=0.04, cx=0.005, t_post=0.4):
    S = W.S
    st = 'L' if swing == 'right' else 'R'
    sw = 'R' if swing == 'right' else 'L'
    F = {'L': list(S['FL']), 'R': list(S['FR'])}
    c0 = np.array(S['c']); c1 = np.array(F[st]) + np.array([cx, 0.0])
    ok = run(W, t_shift, lambda s: (c0 + (c1-c0)*smooth(s), Pz, F['L'], F['R'], 0.0, 0.0, 'D'))
    if not ok: return False
    ok = run(W, t_hold, lambda s: (c1, Pz, F['L'], F['R'], 0.0, 0.0, st))
    if not ok: return False
    f = W.o['foot']; print(f"pre-lift forces L={f['left']['force_N']:.0f} R={f['right']['force_N']:.0f}")
    set_gains(swing=swing)
    start = np.array(F[sw]); end = np.array(target_xy, float)
    def sfn(s):
        xy = start + (end-start)*smooth((s-0.25)/0.5)
        z = h*(1-math.cos(2*math.pi*s))/2
        if s > 0.5: z = h*(1-math.cos(2*math.pi*s))/2 - 0.004*smooth((s-0.75)/0.25)
        FF = dict(F); FF[sw] = [float(xy[0]), float(xy[1])]
        zz = {'L':0.0,'R':0.0}; zz[sw] = z
        return (c1, Pz, FF['L'], FF['R'], zz['L'], zz['R'], st)
    ok = run(W, t_swing, sfn)
    if not ok: return False
    F[sw] = [float(end[0]), float(end[1])]
    zz = {'L':0.0,'R':0.0}; zz[sw] = -0.004
    ok = run(W, 0.2, lambda s: (c1, Pz, F['L'], F['R'], zz['L'], zz['R'], st))
    f = W.o['foot']; print(f"touchdown forces L={f['left']['force_N']:.0f} R={f['right']['force_N']:.0f}")
    set_gains(None)
    ok = run(W, t_post, lambda s: (c1, Pz, F['L'], F['R'], zz['L']*(1-s), zz['R']*(1-s), st))
    vL, vR, yL, yR = rel_feet(W.o)
    print("planned rel R-L", np.round(np.array(F['R'])-np.array(F['L']),4), "measured", np.round((vR-vL)[:2],4), "dz", round((vR-vL)[2],4), "yaws", round(yL,3), round(yR,3))
    S['FL'] = F['L']; S['FR'] = F['R']
    return ok
'''
src = open('walk.py').read()
if 'def do_step' not in src:
    open('walk.py','w').write(src + add)

import os, sys, math, json
sys.path.insert(0, os.getcwd())
import walk, fk, numpy as np
from robot_sdk import robot
S = json.load(open('state.json'))
S['c'] = [ (S['FL'][0]+S['FR'][0])/2 + 0.005, (S['FL'][1]+S['FR'][1])/2 ]
W = walk.Walker(S, verbose=25, ki=0.5)
Pz = 0.99
ok = walk.do_step(W, 'right', [S['FR'][0] + 0.10, S['FR'][1]], Pz)
print("step ok", ok)
if ok:
    F_L, F_R = S['FL'], S['FR']
    c0 = np.array(S['c']); c1 = np.array([(F_L[0]+F_R[0])/2 + 0.005, (F_L[1]+F_R[1])/2])
    ok = walk.run(W, 2.0, lambda s: (c0 + (c1-c0)*walk.smooth(s), Pz, F_L, F_R, 0.0, 0.0, 'D'))
    ok = ok and walk.run(W, 1.0, lambda s: (c1, Pz, F_L, F_R, 0.0, 0.0, 'D'))
print("final ok", ok, "aborted", W.aborted, "odo", W.o['odometry'])
W.save()

