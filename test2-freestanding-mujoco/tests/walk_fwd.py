from h2 import body, kin, robot
body.start(fresh=True)
body.wait(2.0)
r = body.walk(forward=1.0)
print({k: v for k, v in r.items() if k != "status"}, r["status"]["upright"], "t", body.obs["time"])
r = body.walk(turn=1.57)
print({k: v for k, v in r.items() if k != "status"}, r["status"]["upright"], "t", body.obs["time"])
