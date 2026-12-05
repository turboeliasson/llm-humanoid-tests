import os, sys, json, glob, numpy as np
files = sorted(glob.glob('log_*.json'), key=lambda f: int(f.split('_')[1].split('.')[0]))
L = json.load(open(files[-1]))
G = [r for r in L if 'k' in r]
print(len(G))
for r in G:
    if r['k'] % 4 == 0 and r['k'] <= 300:
        print(f"k={r['k']:3d} {r['sup']} c=({r['c'][0]:+.3f},{r['c'][1]:+.3f}) cm=({r['cm'][0]:+.3f},{r['cm'][1]:+.3f}) vy={r['v'][1]:+.2f} dpy={r['dp'][1]:+.3f} p=({r['p'][0]:+.3f},{r['p'][1]:+.3f}) roll={r['roll']:+.3f} rawL=({r['raw'][0][0]:+.3f},{r['raw'][0][1]:+.3f}) rawR=({r['raw'][1][0]:+.3f},{r['raw'][1][1]:+.3f}) tL={r['tilt'][0][1]:+.3f} tR={r['tilt'][1][1]:+.3f} F=({r['FLf']:.0f},{r['FRf']:.0f}) cLy={None if r['copL'] is None else round(r['copL'][1],3)} cRy={None if r['copR'] is None else round(r['copR'][1],3)} off=({r['off'][0]:+.3f},{r['off'][1]:+.3f})")

