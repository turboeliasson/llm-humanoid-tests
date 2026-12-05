import os, sys
sys.path.insert(0, os.getcwd())
import fk, numpy as np
from robot_sdk import robot
body = [j for j in robot.JOINTS if not (j.startswith('lh_') or j.startswith('rh_'))]
def state(o):
    q = o['joint_pos']; T = fk.fk_all(q)
    c = fk.com(q, T); R = fk.quat2mat(o['imu']['quat_wxyz'])
    sl = fk.point('left_sole', T)[0]; sr = fk.point('right_sole', T)[0]
    cw = R @ c; mid = R @ ((sl+sr)/2)
    return (cw - mid), R
o = robot.observe()
rel, R = state(o)
print("t", o['time'], "com rel sole-mid (world)", np.round(rel,4), "pitch", o['imu']['pitch'], "gyro", np.round(o['imu']['gyro'],3))
# stiffen
kp = {}; kd = {}
for s in ('left','right'):
    for j in ['hip_pitch','hip_roll','hip_yaw','knee']:
        kp[f'{s}_{j}_joint'] = 2000.0; kd[f'{s}_{j}_joint'] = 25.0
    kp[f'{s}_ankle_pitch_joint'] = 1000.0; kd[f'{s}_ankle_pitch_joint'] = 6.0
    kp[f'{s}_ankle_roll_joint'] = 500.0; kd[f'{s}_ankle_roll_joint'] = 4.0
kp['waist_pitch_joint']=1500.; kd['waist_pitch_joint']=40.
kp['waist_roll_joint']=1500.; kd['waist_roll_joint']=40.
robot.set_gains(kp=kp, kd=kd)
base = {j: 0.0 for j in body}
base.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,
             'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,
             'left_shoulder_pitch_joint':0.35,'right_shoulder_pitch_joint':0.35,'left_shoulder_roll_joint':0.18,'right_shoulder_roll_joint':-0.18,
             'left_elbow_joint':0.87,'right_elbow_joint':0.87})
lean = 0.0; arm = 0.0; ank = 0.0
xt = 0.0
prev = None
for i in range(100):
    rel, R = state(o)
    e = rel[0] - xt
    v = 0.0 if prev is None else (rel[0]-prev)/0.02
    prev = rel[0]
    cap = e + 0.3*v   # crude capture-point-ish
    lean_t = float(np.clip(-cap*4.0, 0.0, 0.5))
    arm_t = float(np.clip(-cap*10.0, 0.0, 1.5))
    ank_t = float(np.clip(-cap*1.0, -0.1, 0.15))
    lean += np.clip(lean_t-lean, -0.03, 0.03)
    arm += np.clip(arm_t-arm, -0.06, 0.06)
    ank += np.clip(ank_t-ank, -0.01, 0.01)
    cmd = dict(base)
    cmd['waist_pitch_joint'] = lean
    cmd['left_shoulder_pitch_joint'] = 0.35 - arm; cmd['right_shoulder_pitch_joint'] = 0.35 - arm
    cmd['left_ankle_pitch_joint'] = -0.25 - ank; cmd['right_ankle_pitch_joint'] = -0.25 - ank
    robot.command(q=cmd)
    o = robot.step(1)
    if i % 5 == 0:
        f = o['foot']
        print(f"t={o['time']:.2f} relx={rel[0]:.3f} rely={rel[1]:.3f} v={v:.2f} lean={lean:.2f} arm={arm:.2f} ank={ank:.2f} pitch={o['imu']['pitch']:.3f} roll={o['imu']['roll']:.3f} FL={f['left']['force_N']:.0f} FR={f['right']['force_N']:.0f} copL={f['left']['cop_xy_in_sole']} copR={f['right']['cop_xy_in_sole']}")
import json
json.dump({'lean':lean,'arm':arm,'ank':ank}, open('rec_state.json','w'))

