from h2 import body, hand, eyes, kin, robot, jev
import math, numpy as np
body.start()
def od():
    o = body.obs["odometry"]; return np.array([o["x"], o["y"], o["yaw"]])
def trial(cmd, T=3.0):
    cmd = np.asarray(cmd, float)
    log = []
    t0 = body.obs["time"]
    while body.obs["time"] < t0 + T:
        cur = np.asarray(body.vel, float)
        body.vel = tuple(float(v) for v in cur + np.clip(cmd - cur, -0.03, 0.03))
        body.tick()
        log.append((body.obs["time"], *od()))
    body.vel = (0.0, 0.0, 0.0)
    L = np.array(log)
    a = L[len(L)//3]; b = L[-1]
    dt = b[0]-a[0]; yaw = 0.5*(a[3]+b[3])
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = b[1]-a[1], b[2]-a[2]
    vf, vl, w = (c*dx+s*dy)/dt, (-s*dx+c*dy)/dt, (b[3]-a[3])/dt
    body.wait(0.8); body.settle()
    e = od()
    print(f"cmd {cmd} -> steady vf={vf:.3f} vl={vl:.3f} w={w:.3f}; end {np.round(e,3)}; stop-drift {np.round(e-b[1:],3)}")
print("start", od())
trial([0.3,0,0]); trial([-0.2,0,0]); trial([0,0.2,0]); trial([0,-0.2,0]); trial([0,0,0.6],2.0); trial([0,0,-0.6],2.0); trial([0,0,0],2.0)
trial([0.3,0,-0.3]); trial([0.15,0,0])
print(body.status())

