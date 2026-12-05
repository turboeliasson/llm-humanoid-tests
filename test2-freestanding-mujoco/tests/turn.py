from h2 import body, kin, robot
body.start(fresh=True)
body.wait(2.0)
r = body.walk(turn=1.57)
print({k: v for k, v in r.items() if k != "status"}, r["status"]["upright"], "t", body.obs["time"], "feet", {s: (body.feet[s][0].round(3).tolist()[:2], round(body.feet[s][1], 2)) for s in body.feet})
if r["ok"]:
    r = body.walk(forward=0.4)
    print({k: v for k, v in r.items() if k != "status"}, r["status"]["upright"], "t", body.obs["time"])
