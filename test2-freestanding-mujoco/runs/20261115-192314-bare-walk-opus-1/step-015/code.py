import os, sys, json, glob, numpy as np
sys.path.insert(0, os.getcwd())
files = sorted(glob.glob('log_*.json'), key=lambda f: int(f.split('_')[1].split('.')[0]))
print(files)
# call-12 log: walker records with qerr during single support on left
L = json.load(open(files[-2]))
print(len(L), L[0].keys())
legs = ['left_hip_pitch_joint','left_hip_roll_joint','left_hip_yaw_joint','left_knee_joint','left_ankle_roll_joint','left_ankle_pitch_joint',
        'right_hip_pitch_joint','right_hip_roll_joint','right_hip_yaw_joint','right_knee_joint','right_ankle_roll_joint','right_ankle_pitch_joint']
for r in L:
    if 'qerr' in r and 28.4 <= r['t'] <= 30.0 and int(round(r['t']*50)) % 5 == 0:
        print(f"t={r['t']:.2f} roll={r['roll']:+.3f} cm_y={r['cm'][1]:+.3f} FL={r['FLf']:.0f} FR={r['FRf']:.0f} tauA={np.round(r['tauA'],1).tolist()} " + " ".join(f"{j.split('_')[0][0]}{j.split('_')[1][:2]}{j.split('_')[2][:2]}={r['qerr'][j]*1000:+.1f}" for j in legs))

