import re
src = open('walk.py').read()
new_gains = r'''
GAINS = dict(hip_kp=2000., hip_kd=80., yaw_kd=10., knee_kp=2000., knee_kd=60.,
             ap_kp=1000., ap_kd=80., ar_kp=500., ar_kd=30., sw_ap_kp=300., sw_ap_kd=3., sw_ar_kp=200., sw_ar_kd=2.,
             waist_kp=1500., waist_kd=80.)
def set_gains(swing=None):
    G = GAINS
    kp = {}; kd = {}
    for s in ('left','right'):
        kp[f'{s}_hip_pitch_joint'] = G['hip_kp']; kd[f'{s}_hip_pitch_joint'] = G['hip_kd']
        kp[f'{s}_hip_roll_joint'] = G['hip_kp']; kd[f'{s}_hip_roll_joint'] = G['hip_kd']
        kp[f'{s}_hip_yaw_joint'] = G['hip_kp']; kd[f'{s}_hip_yaw_joint'] = G['yaw_kd']
        kp[f'{s}_knee_joint'] = G['knee_kp']; kd[f'{s}_knee_joint'] = G['knee_kd']
        if s == swing:
            kp[f'{s}_ankle_pitch_joint'] = G['sw_ap_kp']; kd[f'{s}_ankle_pitch_joint'] = G['sw_ap_kd']
            kp[f'{s}_ankle_roll_joint'] = G['sw_ar_kp']; kd[f'{s}_ankle_roll_joint'] = G['sw_ar_kd']
        else:
            kp[f'{s}_ankle_pitch_joint'] = G['ap_kp']; kd[f'{s}_ankle_pitch_joint'] = G['ap_kd']
            kp[f'{s}_ankle_roll_joint'] = G['ar_kp']; kd[f'{s}_ankle_roll_joint'] = G['ar_kd']
    for j in ['waist_pitch_joint','waist_roll_joint','waist_yaw_joint']:
        kp[j] = G['waist_kp']; kd[j] = G['waist_kd']
    robot.set_gains(kp=kp, kd=kd)
'''
start = src.index('def set_gains(swing=None):')
end = src.index('def measure(o):')
src = src[:start] + new_gains.strip() + '\n\n' + src[end:]
open('walk.py','w').write(src)

import os, sys, math, json
sys.path.insert(0, os.getcwd())
import walk, fk, numpy as np
from robot_sdk import robot
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
W = walk.Walker(S, verbose=10, ki=0.5)
W.blend = ({j: q[j] for j in walk.BODY}, 1.5)
FL = S['FL']; FR = S['FR']
mid = [(FL[0]+FR[0])/2 + 0.005, (FL[1]+FR[1])/2]
h0 = S['Pz']; Pz1 = 0.99
def run(dur, fn):
    n = int(round(dur/0.02))
    for i in range(n):
        if W.aborted: return False
        W.tick(*fn((i+1)/n))
    return not W.aborted
ok = run(2.0, lambda s: (mid, h0 + (Pz1-h0)*walk.smooth(s), FL, FR, 0.0, 0.0, 'D'))
ok = ok and run(3.0, lambda s: (mid, Pz1, FL, FR, 0.0, 0.0, 'D'))
if ok:
    yl = mid[1] + 0.5*(FL[1]-mid[1])
    ok = ok and run(2.5, lambda s: ([mid[0], mid[1] + (yl-mid[1])*walk.smooth(s)], Pz1, FL, FR, 0.0, 0.0, 'D'))
    ok = ok and run(1.0, lambda s: ([mid[0], yl], Pz1, FL, FR, 0.0, 0.0, 'D'))
    ok = ok and run(2.5, lambda s: ([mid[0], yl + (mid[1]-yl)*walk.smooth(s)], Pz1, FL, FR, 0.0, 0.0, 'D'))
    ok = ok and run(1.0, lambda s: (mid, Pz1, FL, FR, 0.0, 0.0, 'D'))
print("ok", ok, "aborted", W.aborted)
W.save()

