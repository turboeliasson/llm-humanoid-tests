import pickle, numpy as np, math
L = pickle.load(open("steplog4.pkl", "rb"))
starts = [i for i in range(1, len(L)) if L[i]["support"] != "both" and L[i-1]["support"] == "both"]
print("single-support starts at", starts, "of", len(L))
s0 = starts[-1]
seg = L[s0:]
prev = None
for j, x in enumerate(seg):
    ph = (x["support"], x["swing"])
    r = math.degrees(x["roll"])
    if j % 10 == 0 or ph != prev or abs(r) > 2.0 and j % 2 == 0:
        o = x["odo"]
        print(f"{x['t']-seg[0]['t']:6.2f} sup={x['support']:5s} sw={str(x['swing']):5s} roll={r:6.1f} pit={math.degrees(x['pitch']):5.1f} "
              f"fl={x['fl']:5.0f} fr={x['fr']:5.0f} com=({x['com'][0]:.3f},{x['com'][1]:.3f}) comt=({x['comt'][0]:.3f},{x['comt'][1]:.3f}) "
              f"pL=({x['pL'][0]:.3f},{x['pL'][1]:.3f}) pR=({x['pR'][0]:.3f},{x['pR'][1]:.3f}) yawL={x['yawL']:.3f} yawR={x['yawR']:.3f} odo=({o['x']:.3f},{o['y']:.3f},{o['yaw']:.3f})")
    prev = ph
    if abs(r) > 40:
        break

