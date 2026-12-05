import pickle, numpy as np, math
L = pickle.load(open("steplog2.pkl", "rb"))
print(len(L), "ticks")
prev_phase = None
for i, x in enumerate(L):
    phase = (x["support"], x["swing"])
    if i % 12 == 0 or phase != prev_phase:
        o = x["odo"]
        print(f"{x['t']:7.2f} sup={x['support']:5s} sw={str(x['swing']):5s} roll={math.degrees(x['roll']):5.1f} pit={math.degrees(x['pitch']):5.1f} "
              f"fl={x['fl']:5.0f} fr={x['fr']:5.0f} yawL={x['yawL']:6.3f} yawR={x['yawR']:6.3f} odo=({o['x']:.3f},{o['y']:.3f},{o['yaw']:.3f}) "
              f"pL=({x['pL'][0]:.3f},{x['pL'][1]:.3f}) pR=({x['pR'][0]:.3f},{x['pR'][1]:.3f})")
    prev_phase = phase

