import pickle, numpy as np, math
L = pickle.load(open("steplog2.pkl", "rb"))
# segment into steps by swing flag transitions
idx = [i for i in range(1, len(L)) if L[i]["swing"] and not L[i-1]["swing"]]
ends = [i for i in range(1, len(L)) if not L[i]["swing"] and L[i-1]["swing"]]
print("swing starts", idx, "ends", ends)
for s0, e0 in zip(idx, ends):
    side = L[s0]["swing"]
    sw = L[s0:e0]
    oy = np.array([x["odo"]["yaw"] for x in sw]); oyd = np.diff(oy)
    pre = L[max(0, s0-100):s0]
    post = L[e0:e0+150]
    key = "fl" if side == "left" else "fr"
    pkey = "pL" if side == "left" else "pR"
    pp = np.array([x[pkey] for x in post])
    print(f"--- swing {side}: dur={sw[-1]['t']-sw[0]['t']:.2f}s odo yaw range in swing [{oy.min():.3f},{oy.max():.3f}] "
          f"pre-swing yaw range [{min(x['odo']['yaw'] for x in pre):.3f},{max(x['odo']['yaw'] for x in pre):.3f}] "
          f"pre stance force {np.mean([x['fr' if side=='left' else 'fl'] for x in pre]):.0f}")
    print("   post-landing", key, "every 0.1s:", [round(x[key]) for x in post[::5]])
    print("   post-landing foot pos x/y range (mm):", np.round((pp.max(0)-pp.min(0))*1000,1).tolist())
    print("   pre-swing roll/pitch mean (deg):", round(math.degrees(np.mean([x['roll'] for x in pre])),2), round(math.degrees(np.mean([x['pitch'] for x in pre])),2))

