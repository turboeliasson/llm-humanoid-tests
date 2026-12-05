import pickle, numpy as np, math
L = pickle.load(open("steplog4.pkl", "rb"))
s0 = 1562
seg = L[s0:]
t0 = seg[0]["t"]
for j, x in enumerate(seg):
    tt = x["t"] - t0
    if tt < 2.4 or tt > 7.55: continue
    if j % 5 != 0 and not (x["swing"] is None and seg[j-1]["swing"]): continue
    o = x["odo"]
    print(f"{tt:6.2f} sup={x['support']:5s} sw={str(x['swing']):5s} roll={math.degrees(x['roll']):5.1f} pit={math.degrees(x['pitch']):5.1f} "
          f"fl={x['fl']:5.0f} fr={x['fr']:5.0f} com=({x['com'][0]:.3f},{x['com'][1]:.3f}) comt=({x['comt'][0]:.3f},{x['comt'][1]:.3f}) "
          f"pL=({x['pL'][0]:.3f},{x['pL'][1]:.3f}) yawL={x['yawL']:.3f} odo=({o['x']:.3f},{o['y']:.3f},{o['yaw']:.3f})")
# compare: previous successful left step (second single-support segment start 1051): com y vs right foot at the same phases
print("---- previous left step (success) post-landing summary")
s1 = 513
seg2 = L[s1:1051]
e = [i for i in range(1, len(seg2)) if not seg2[i]["swing"] and seg2[i-1]["swing"]][0]
for x in seg2[e:e+200:10]:
    print(f"{x['t']-seg2[e]['t']:5.2f} roll={math.degrees(x['roll']):5.1f} fl={x['fl']:5.0f} fr={x['fr']:5.0f} com_y={x['com'][1]:.3f} comt_y={x['comt'][1]:.3f} pR_y={x['pR'][1]:.3f} pL=({x['pL'][0]:.3f},{x['pL'][1]:.3f})")

