# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 7 of at most 20.

# Your earlier turns

## Turn 1

```python
obs = robot.observe()
q = dict(obs["joint_pos"])
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
arm = ARM_JOINTS["right"]; H = HAND_JOINTS["right"]; th = H["thumb"]; ix = H["index"]
print("arm", arm); print("thumb", th); print("index", ix)
for j in arm + th + ix: print(j, round(q[j], 3), np.round(kin.limits[j], 3))
hp = hand_point(obs, "right"); print("pinch", np.round(hp, 4), "cube", cube)
print("R_hand", np.round(kin.fk(q, "right_hand_C_MC")[:3, :3], 3))

def tips(qq):
    return (kin.position(qq, "right_thumb_DP"), kin.position(qq, "right_index_DP"),
            kin.position(qq, "right_hand_C_MC", PALM_POINT["right"]))

def fingers(qq, cfe, caa, imcp, ipip):
    qq = dict(qq)
    lo, hi = kin.limits[th[0]]; qq[th[0]] = float(np.clip(cfe, lo, hi))
    qq[th[1]] = caa; qq[th[2]] = -0.49; qq[th[3]] = 0.0; qq[th[4]] = 0.03
    qq[ix[0]] = imcp; qq[ix[1]] = 0.29; qq[ix[2]] = ipip; qq[ix[3]] = 0.03
    return qq

t, i, p = tips(fingers(q, 1.87, 0.27, 0.95, 0.55))
print("REF pinch aperture", round(np.linalg.norm(t - i), 4), "mid-pinchpt", round(np.linalg.norm((t + i) / 2 - p), 4))
grid = []
for cfe in [1.3, 1.6, 1.87]:
    for caa in [0.0, 0.27]:
        for imcp in [0.3, 0.6]:
            qq = fingers(q, cfe, caa, imcp, 0.25)
            t, i, p = tips(qq)
            grid.append((round(np.linalg.norm(t - i), 4), cfe, caa, imcp, round(np.linalg.norm((t + i) / 2 - p), 4)))
for g in sorted(grid): print("aperture,cfe,caa,imcp,midoff", g)
best_open = min(grid, key=lambda g: abs(g[0] - 0.085))
print("chosen open", best_open)

# Phase 1: lift hand 10 cm straight up (clear table edge)
sol, err = kin.ik_position(q, "right_hand_C_MC", hp + np.array([0, 0, 0.10]), arm, offset=PALM_POINT["right"])
q_lift = dict(q); q_lift.update(sol)
print("lift ik err", round(err, 4))
obs = robot.move_joints({j: q_lift[j] for j in arm}, 1.5)
ql = dict(obs["joint_pos"]); print("after lift pinch", np.round(hand_point(obs, "right"), 4))

# Phase 2: search wrist roll for horizontal thumb-index axis at hover
roll = arm[4]; others = [j for j in arm if j != roll]
target = cube + np.array([0, 0, 0.13])
lo, hi = kin.limits[roll]; cands = []
for r in np.linspace(lo, hi, 13):
    q0 = fingers(ql, best_open[1], best_open[2], best_open[3], 0.25); q0[roll] = float(r)
    s, e = kin.ik_position(q0, "right_hand_C_MC", target, others, offset=PALM_POINT["right"])
    qq = dict(q0); qq.update(s)
    for j in arm: qq[j] = float(np.clip(qq[j], *kin.limits[j]))
    t, i, p = tips(qq); e = np.linalg.norm(p - target)
    u = (t - i) / np.linalg.norm(t - i)
    d = p - kin.position(qq, "right_wrist_yaw_link"); d /= np.linalg.norm(d)
    dq = sum(abs(qq[j] - ql[j]) for j in arm)
    score = abs(u[2]) + 0.3 * max(0, d[2] + 0.3) + 0.05 * dq + 10 * max(0, e - 0.01)
    cands.append((score, float(r), e, u, d, dq, qq))
cands.sort(key=lambda c: c[0])
for c in cands[:5]: print("score %.3f roll %.2f err %.4f u %s d %s dq %.2f" % (c[0], c[1], c[2], np.round(c[3], 2), np.round(c[4], 2), c[5]))
qh = cands[0][6]

# Path safety check (linear joint interpolation)
links = ["right_hand_C_MC"] + [f"right_{f}_DP" for f in ["thumb", "index", "middle", "ring", "pinky"]]
minz = 9.0
for a in np.linspace(0, 1, 25):
    qa = {k: ql[k] + a * (qh.get(k, ql[k]) - ql[k]) for k in ql}
    for L in links:
        pt = kin.position(qa, L)
        if pt[0] > -0.25: minz = min(minz, pt[2])
print("min z over table along path", round(minz, 4))
if cands[0][2] < 0.015 and minz > 1.09:
    obs = robot.move_joints({j: qh[j] for j in arm + th + ix}, 2.5)
    qn = obs["joint_pos"]
    t, i, p = tips(qn)
    print("HOVER pinch", np.round(hand_point(obs, "right"), 4), "target", np.round(target, 4))
    print("thumb", np.round(t, 4), "index", np.round(i, 4), "aperture", round(np.linalg.norm(t - i), 4))
    print("all tips z", {f: round(obs["bodies"][f"right_{f}_DP"][2], 4) for f in ["thumb", "index", "middle", "ring", "pinky"]})
    print("hover arm q", {j: round(qn[j], 4) for j in arm})
    print("hover finger q", {j: round(qn[j], 4) for j in th + ix})
    print("cube now", obs["perceived_objects"].get("orange_cube"))
else:
    print("NOT MOVING to hover: unsafe or IK error")
```

Output:
```
arm ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
thumb ['right_thumb_CMC_FE', 'right_thumb_CMC_AA', 'right_thumb_MCP_FE', 'right_thumb_MCP_AA', 'right_thumb_IP']
index ['right_index_MCP_FE', 'right_index_MCP_AA', 'right_index_PIP', 'right_index_DIP']
right_shoulder_pitch_joint 0.091 [-2.618  1.833]
right_shoulder_roll_joint -0.221 [-2.494  0.517]
right_shoulder_yaw_joint -0.04 [-2.618  2.618]
right_elbow_joint -0.471 [-0.986  3.071]
right_wrist_roll_joint 1.558 [-2.618  2.618]
right_wrist_pitch_joint -0.017 [-0.576  0.576]
right_wrist_yaw_joint -0.861 [-1.22  1.22]
right_thumb_CMC_FE 1.821 [-0.175  1.92 ]
right_thumb_CMC_AA 0.144 [-0.349  0.349]
right_thumb_MCP_FE -0.493 [-0.524  1.396]
right_thumb_MCP_AA 0.074 [-0.349  0.349]
right_thumb_IP 0.03 [0.    1.745]
right_index_MCP_FE 0.948 [-0.175  1.571]
right_index_MCP_AA 0.291 [-0.349  0.349]
right_index_PIP 0.547 [0.    1.745]
right_index_DIP 0.03 [0.    1.396]
pinch [-0.351  -0.2473  1.0829] cube [-0.0535 -0.1453  1.0566]
R_hand [[ 0.742  0.021  0.67 ]
 [ 0.173 -0.972 -0.161]
 [ 0.647  0.236 -0.725]]
REF pinch aperture 0.0277 mid-pinchpt 0.0152
aperture,cfe,caa,imcp,midoff (np.float64(0.0618), 1.87, 0.27, 0.6, np.float64(0.0252))
aperture,cfe,caa,imcp,midoff (np.float64(0.0657), 1.6, 0.27, 0.6, np.float64(0.0267))
aperture,cfe,caa,imcp,midoff (np.float64(0.0729), 1.3, 0.27, 0.6, np.float64(0.0335))
aperture,cfe,caa,imcp,midoff (np.float64(0.0815), 1.87, 0.27, 0.3, np.float64(0.0362))
aperture,cfe,caa,imcp,midoff (np.float64(0.0849), 1.6, 0.27, 0.3, np.float64(0.037))
aperture,cfe,caa,imcp,midoff (np.float64(0.0883), 1.87, 0.0, 0.6, np.float64(0.0149))
aperture,cfe,caa,imcp,midoff (np.float64(0.0899), 1.3, 0.27, 0.3, np.float64(0.0426))
aperture,cfe,caa,imcp,midoff (np.float64(0.0916), 1.6, 0.0, 0.6, np.float64(0.0174))
aperture,cfe,caa,imcp,midoff (np.float64(0.0981), 1.3, 0.0, 0.6, np.float64(0.0284))
aperture,cfe,caa,imcp,midoff (np.float64(0.1084), 1.87, 0.0, 0.3, np.float64(0.0248))
aperture,cfe,caa,imcp,midoff (np.float64(0.1116), 1.6, 0.0, 0.3, np.float64(0.0259))
aperture,cfe,caa,imcp,midoff (np.float64(0.1163), 1.3, 0.0, 0.3, np.float64(0.0348))
chosen open (np.float64(0.0849), 1.6, 0.27, 0.3, np.float64(0.037))
lift ik err 0.001
after lift pinch [-0.351  -0.247   1.1794]
score 0.422 roll 0.00 err 0.0031 u [-0.46  0.88  0.13] d [ 0.99  0.02 -0.1 ] dq 4.57
score 0.567 roll -0.44 err 0.0030 u [-0.51  0.83 -0.24] d [ 1.    0.04 -0.08] dq 5.12
score 0.631 roll 2.62 err 0.0031 u [-0.27 -0.87  0.41] d [ 0.97  0.13 -0.19] dq 3.78
score 0.745 roll 0.44 err 0.0032 u [-0.4   0.77  0.5 ] d [ 0.99  0.01 -0.13] dq 3.96
score 0.876 roll -2.62 err 0.0028 u [-0.4  -0.79 -0.47] d [ 0.98  0.16 -0.13] dq 7.12
min z over table along path 1.0895
NOT MOVING to hover: unsafe or IK error
```

## Turn 2

```python
import itertools
obs = robot.observe(); q = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]; H = HAND_JOINTS["right"]; th = H["thumb"]; ix = H["index"]; HL = "right_hand_C_MC"
P = np.array([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(8)])
cube = np.median(P, axis=0); print("cube std", np.round(P.std(0), 4), "median", np.round(cube, 4))
cz = 1.06
def tf(T, p): return T[:3, :3] @ np.asarray(p) + T[:3, 3]
def itf(T, p): return T[:3, :3].T @ (np.asarray(p) - T[:3, 3])
def wf(qq, f): qq = dict(qq); qq.update(f); return qq
REF = {th[0]: 1.87, th[1]: 0.27, th[2]: -0.49, th[3]: 0.0, th[4]: 0.03, ix[0]: 0.95, ix[1]: 0.29, ix[2]: 0.55, ix[3]: 0.03}
qr = wf(q, REF); pw = kin.position(qr, HL, PALM_POINT["right"])
print("offset check", np.round(pw - tf(kin.fk(qr, HL), PALM_POINT["right"]), 6))
tpad = itf(kin.fk(qr, "right_thumb_DP"), pw); ipad = itf(kin.fk(qr, "right_index_DP"), pw)
def pads(qq): return tf(kin.fk(qq, "right_thumb_DP"), tpad), tf(kin.fk(qq, "right_index_DP"), ipad)
best = None
for cfe, caa, imcp, ipip in itertools.product([1.5, 1.7, 1.87], [0.0, 0.12], [0.0, 0.15, 0.3], [0.1, 0.3]):
    f = dict(REF); f.update({th[0]: cfe, th[1]: caa, ix[0]: imcp, ix[2]: ipip})
    a_, b_ = pads(wf(q, f)); s = np.linalg.norm(a_ - b_)
    if best is None or abs(s - 0.09) < best[0]: best = (abs(s - 0.09), s, f)
OPEN = best[2]; print("OPEN", {k[6:]: round(v, 3) for k, v in OPEN.items()}, "padsep", round(best[1], 4))
Tq = kin.fk(q, HL); ac = None
for a in np.linspace(0, 1, 41):
    f = {k: OPEN[k] + a * (REF[k] - OPEN[k]) for k in REF}
    a_, b_ = pads(wf(q, f))
    if np.linalg.norm(a_ - b_) <= 0.05 and ac is None:
        ac = a; g_local = itf(Tq, (a_ + b_) / 2); u_local = Tq[:3, :3].T @ (a_ - b_); u_local /= np.linalg.norm(u_local)
a0, b0 = pads(wf(q, OPEN)); g_open = itf(Tq, (a0 + b0) / 2)
print("contact a", ac, "g_local", np.round(g_local, 4), "u_local", np.round(u_local, 3), "mid drift", round(np.linalg.norm(g_open - g_local), 4))
d_local = g_local / np.linalg.norm(g_local)
def frame(e1, d):
    e1 = e1 / np.linalg.norm(e1); e2 = d - d.dot(e1) * e1; e2 /= np.linalg.norm(e2); return np.column_stack([e1, e2, np.cross(e1, e2)])
L = frame(u_local, d_local)
def Rdes(s, tilt): return frame(np.array([0, s, 0.0]), np.array([np.cos(tilt), 0, -np.sin(tilt)])) @ L.T
def rot_err(R, Rd):
    Re = Rd @ R.T; ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v * (ang / (2 * np.sin(ang)) if np.sin(ang) > 1e-3 else 0.5)
def err(qq, pd, Rd, w):
    T = kin.fk(qq, HL); return np.concatenate([pd - tf(T, g_local), w * rot_err(T[:3, :3], Rd)])
def ik_pose(q0, pd, Rd, w=0.25, iters=80):
    qq = dict(q0)
    for it in range(iters):
        e = err(qq, pd, Rd, w)
        if np.linalg.norm(e) < 1e-3: break
        J = np.zeros((6, 7))
        for k, j in enumerate(arm):
            qd = dict(qq); qd[j] += 1e-4; J[:, k] = (e - err(qd, pd, Rd, w)) / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), e); dq *= min(1.0, 0.25 / (np.abs(dq).max() + 1e-9))
        for k, j in enumerate(arm):
            lo, hi = kin.limits[j]; qq[j] = float(np.clip(qq[j] + dq[k], lo + 0.01, hi - 0.01))
    s, _ = kin.ik_position(qq, HL, pd, arm, offset=tuple(g_local)); qq.update(s)
    for j in arm: qq[j] = float(np.clip(qq[j], *kin.limits[j]))
    T = kin.fk(qq, HL); return qq, np.linalg.norm(pd - tf(T, g_local)), np.linalg.norm(rot_err(T[:3, :3], Rd))
FING = ["thumb", "index", "middle", "ring", "pinky"]; extra = []
for f_ in FING:
    for suf in ["PP", "MP", "MC", "IP"]:
        try: kin.position(q, f"right_{f_}_{suf}"); extra.append(f"right_{f_}_{suf}")
        except Exception: pass
PTS = [HL, "right_wrist_yaw_link"] + [f"right_{f_}_DP" for f_ in FING] + extra; print("extra links", extra)
def inside(p, m): return min(0.025 + m - abs(p[0] - cube[0]), 0.025 + m - abs(p[1] - cube[1]), cz + 0.025 + m - p[2])
def check(qq, m=0.008):
    pts = [kin.position(qq, Lk) for Lk in PTS]; tp, ip_ = pads(qq)
    return min(p[2] for p in pts), max(inside(p, m) for p in pts), max(inside(tp, 0.012), inside(ip_, 0.012))
pg = np.array([cube[0], cube[1], cz + 0.005]); res = []
for s, tilt in itertools.product([1, -1], [0.0, 0.25, 0.5, 0.8]):
    for seed_roll in ([0.0] if s == 1 else [2.6]) + [None]:
        q0 = wf(q, OPEN)
        if seed_roll is not None: q0[arm[4]] = seed_roll
        Rd = Rdes(s, tilt); qg, pe, re = ik_pose(q0, pg, Rd)
        mz, pen, ppen = check(qg)
        sc = re + 20 * pe + 50 * max(0, 1.05 - mz) + 50 * max(0, pen) + 50 * max(0, ppen)
        res.append((sc, s, tilt, seed_roll, pe, re, mz, pen, ppen, qg))
res.sort(key=lambda r: r[0])
for r in res[:6]: print("sc %.3f s %d tilt %.2f seed %s perr %.4f rerr %.3f minz %.4f pen %.4f padpen %.4f" % r[:9])
sc, s, tilt, _, pe, re, mz, pen, ppen, qg = res[0]; Rd = Rdes(s, tilt)
qh, peh, reh = ik_pose(qg, pg + np.array([0, 0, 0.10]), Rd)
print("GRASP arm", {j[6:]: round(qg[j], 4) for j in arm}); print("hover perr %.4f rerr %.3f" % (peh, reh))
mzp, penp = 9.0, -1.0; qs = wf(q, {})
for a in np.linspace(0, 1, 30):
    qa = {k: qs[k] + a * (wf(qh, OPEN)[k] - qs[k]) for k in qs}
    for Lk in PTS:
        p = kin.position(qa, Lk)
        if p[0] > -0.22: mzp = min(mzp, p[2])
        penp = max(penp, inside(p, 0.03))
print("path minz %.4f cube pen %.4f" % (mzp, penp))
if peh < 0.01 and pe < 0.01 and mzp > 1.075 and penp < 0:
    obs = robot.move_joints(wf({j: qh[j] for j in arm}, OPEN), 3.0); qn = obs["joint_pos"]; T = kin.fk(qn, HL)
    tp, ip_ = pads(qn)
    print("HOVER g", np.round(tf(T, g_local), 4), "target", np.round(pg + [0, 0, 0.10], 4), "rerr", round(np.linalg.norm(rot_err(T[:3, :3], Rd)), 3))
    print("pads", np.round(tp, 4), np.round(ip_, 4), "sep", round(np.linalg.norm(tp - ip_), 4))
    print("tips z", {f_: round(obs["bodies"][f"right_{f_}_DP"][2], 4) for f_ in FING})
    print("hover arm actual", {j[6:]: round(qn[j], 4) for j in arm}); print("cube now", obs["perceived_objects"].get("orange_cube"))
else:
    print("NOT MOVING")
print("CONST s", s, "tilt", tilt, "g_local", list(np.round(g_local, 5)), "tpad", list(np.round(tpad, 5)), "ipad", list(np.round(ipad, 5)))
```

Output:
```
cube std [0.0047 0.0032 0.0032] median [-0.0576 -0.1508  1.0615]
offset check [0. 0. 0.]
OPEN {'thumb_CMC_FE': 1.7, 'thumb_CMC_AA': 0.12, 'thumb_MCP_FE': -0.49, 'thumb_MCP_AA': 0.0, 'thumb_IP': 0.03, 'index_MCP_FE': 0.3, 'index_MCP_AA': 0.29, 'index_PIP': 0.3, 'index_DIP': 0.03} padsep 0.0883
contact a 0.45 g_local [0.0833 0.0089 0.1298] u_local [ 0.483  0.142 -0.864] mid drift 0.0117
extra links ['right_thumb_PP', 'right_thumb_MP', 'right_thumb_MC', 'right_thumb_IP', 'right_index_PP', 'right_index_MP', 'right_index_MC', 'right_index_IP', 'right_middle_PP', 'right_middle_MP', 'right_middle_MC', 'right_middle_IP', 'right_ring_PP', 'right_ring_MP', 'right_ring_MC', 'right_ring_IP', 'right_pinky_PP', 'right_pinky_MP', 'right_pinky_MC', 'right_pinky_IP']
sc 53.261 s 1 tilt 0.50 seed 0.0 perr 0.0014 rerr 0.249 minz 0.0000 pen 0.0057 padpen 0.0040
sc 53.263 s -1 tilt 0.80 seed None perr 0.0006 rerr 0.271 minz 0.0000 pen 0.0057 padpen 0.0039
sc 53.263 s -1 tilt 0.80 seed 2.6 perr 0.0006 rerr 0.271 minz 0.0000 pen 0.0057 padpen 0.0039
sc 53.292 s -1 tilt 0.50 seed None perr 0.0005 rerr 0.195 minz 0.0000 pen 0.0080 padpen 0.0038
sc 53.292 s -1 tilt 0.50 seed 2.6 perr 0.0005 rerr 0.195 minz 0.0000 pen 0.0080 padpen 0.0038
sc 53.293 s 1 tilt 0.50 seed None perr 0.0008 rerr 0.257 minz 0.0000 pen 0.0062 padpen 0.0042
GRASP arm {'shoulder_pitch_joint': -1.4626, 'shoulder_roll_joint': 0.0207, 'shoulder_yaw_joint': -0.6669, 'elbow_joint': 1.4257, 'wrist_roll_joint': -0.5041, 'wrist_pitch_joint': 0.2086, 'wrist_yaw_joint': -0.9833}
hover perr 0.0020 rerr 0.021
path minz 0.0000 cube pen -0.0028
NOT MOVING
CONST s 1 tilt 0.5 g_local [np.float64(0.08326), np.float64(0.00894), np.float64(0.12975)] tpad [np.float64(0.01906), np.float64(0.00946), np.float64(-0.00026)] ipad [np.float64(0.01787), np.float64(0.00855), np.float64(0.00049)]
```

## Turn 3

```python
import itertools
obs = robot.observe(); q = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]; H = HAND_JOINTS["right"]; th = H["thumb"]; ix = H["index"]; HL = "right_hand_C_MC"
P = np.array([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(10)])
cube = np.median(P, axis=0); cz = 1.06; print("cube median", np.round(cube, 4))
def tf(T, p): return T[:3, :3] @ np.asarray(p) + T[:3, 3]
def wf(qq, f): qq = dict(qq); qq.update(f); return qq
OPEN = {th[0]: 1.7, th[1]: 0.12, th[2]: -0.49, th[3]: 0.0, th[4]: 0.03, ix[0]: 0.3, ix[1]: 0.29, ix[2]: 0.3, ix[3]: 0.03}
g_local = np.array([0.08326, 0.00894, 0.12975]); tpad = np.array([0.01906, 0.00946, -0.00026]); ipad = np.array([0.01787, 0.00855, 0.00049])
u_local = np.array([0.483, 0.142, -0.864]); u_local /= np.linalg.norm(u_local); d_local = g_local / np.linalg.norm(g_local)
hb = np.array(obs["bodies"][HL])
for nm in ["right_index_DP", "right_wrist_yaw_link", "right_elbow_link"]:
    print("fk-obs", nm, round(float(np.linalg.norm(kin.position(q, nm) - np.array(obs["bodies"][nm]))), 5))
FING = ["thumb", "index", "middle", "ring", "pinky"]; valid = {}
for f_ in FING:
    valid[f_] = []
    for suf in ["MC", "PP", "MP", "IP", "DP"]:
        nm = f"right_{f_}_{suf}"
        try: p = kin.position(q, nm)
        except Exception: continue
        if np.linalg.norm(p - hb) < 0.25: valid[f_].append(nm)
print("valid", {k: [x.split("_")[-1] for x in v] for k, v in valid.items()})
BODY = [HL, "right_wrist_yaw_link", "right_elbow_link"] + sum(valid.values(), [])
def pts_of(qq):
    out = {Lk: kin.position(qq, Lk) for Lk in BODY}
    e, w = out["right_elbow_link"], out["right_wrist_yaw_link"]
    for a in (0.33, 0.66): out["fore%.2f" % a] = e + a * (w - e)
    Tt, Ti = kin.fk(qq, "right_thumb_DP"), kin.fk(qq, "right_index_DP")
    out["tpad"] = tf(Tt, tpad); out["ipad"] = tf(Ti, ipad); out["ttip"] = tf(Tt, 1.5 * tpad); out["itip"] = tf(Ti, 1.5 * ipad)
    for f_ in ["middle", "ring", "pinky"]:
        dn = f"right_{f_}_DP"; prev = [x for x in valid[f_] if x != dn]
        if dn in out and prev:
            v = out[dn] - out[prev[-1]]; out[f_ + "tip"] = out[dn] + 0.025 * v / (np.linalg.norm(v) + 1e-9)
    return out
PADS = {"tpad", "ipad", "ttip", "itip", "right_thumb_DP", "right_index_DP"}
def inside(p, m): return min(0.025 + m - abs(p[0] - cube[0]), 0.025 + m - abs(p[1] - cube[1]), cz + 0.025 + m - p[2])
def check(qq, m=0.010, mp=0.006):
    pts = pts_of(qq)
    tz = [(float(p[2]), k) for k, p in pts.items() if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45]
    mz = min(tz) if tz else (9.0, "none")
    pen = max((float(inside(p, mp if k in PADS else m)), k) for k, p in pts.items())
    return mz, pen
def path_check(qa, qb, n=30):
    mz, pen = 9.0, -1.0
    for a in np.linspace(0, 1, n):
        qq = {k: qa[k] + a * (qb[k] - qa[k]) for k in qa}
        for k, p in pts_of(qq).items():
            if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45: mz = min(mz, p[2])
            pen = max(pen, inside(p, 0.03))
    return mz, pen
def frame(e1, d):
    e1 = e1 / np.linalg.norm(e1); e2 = d - d.dot(e1) * e1; e2 /= np.linalg.norm(e2); return np.column_stack([e1, e2, np.cross(e1, e2)])
L = frame(u_local, d_local)
def Rdes(s, tilt): return frame(np.array([0, s, 0.0]), np.array([np.cos(tilt), 0, -np.sin(tilt)])) @ L.T
def rot_err(R, Rd):
    Re = Rd @ R.T; ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v * (ang / (2 * np.sin(ang)) if np.sin(ang) > 1e-3 else 0.5)
def err(qq, pd, Rd, w):
    T = kin.fk(qq, HL); return np.concatenate([pd - tf(T, g_local), w * rot_err(T[:3, :3], Rd)])
def ik_pose(q0, pd, Rd, w=0.25, iters=80):
    qq = dict(q0)
    for it in range(iters):
        e = err(qq, pd, Rd, w)
        if np.linalg.norm(e) < 1e-3: break
        J = np.zeros((6, 7))
        for k, j in enumerate(arm):
            qd = dict(qq); qd[j] += 1e-4; J[:, k] = (e - err(qd, pd, Rd, w)) / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), e); dq *= min(1.0, 0.25 / (np.abs(dq).max() + 1e-9))
        for k, j in enumerate(arm):
            lo, hi = kin.limits[j]; qq[j] = float(np.clip(qq[j] + dq[k], lo + 0.01, hi - 0.01))
    s_, _ = kin.ik_position(qq, HL, pd, arm, offset=tuple(g_local)); qq.update(s_)
    for j in arm: qq[j] = float(np.clip(qq[j], *kin.limits[j]))
    T = kin.fk(qq, HL); return qq, np.linalg.norm(pd - tf(T, g_local)), np.linalg.norm(rot_err(T[:3, :3], Rd))
pg = np.array([cube[0], cube[1], cz + 0.010]); res = []
for s, tilt in itertools.product([1, -1], [0.0, 0.3, 0.55, 0.8, 1.05]):
    for seed in [None, 0.0 if s == 1 else 2.6, -0.5]:
        q0 = wf(q, OPEN)
        if seed is not None: q0[arm[4]] = seed
        Rd = Rdes(s, tilt); qg, pe, re = ik_pose(q0, pg, Rd)
        (mz, mzk), (pen, penk) = check(qg)
        sc = re + 20 * pe + 50 * max(0, 1.045 - mz) + 50 * max(0, pen)
        res.append((sc, s, tilt, seed, pe, re, mz, mzk, pen, penk, qg))
res.sort(key=lambda r: r[0])
for r in res[:8]: print("sc %.3f s %d tilt %.2f seed %s perr %.4f rerr %.3f minz %.4f(%s) pen %.4f(%s)" % r[:10])
chosen = None
for r in res[:6]:
    sc, s, tilt, seed, pe, re, mz, mzk, pen, penk, qg = r
    if pe > 0.006 or mz < 1.042 or pen > 0: continue
    Rd = Rdes(s, tilt); chain = []; qq = qg; ok = True
    for dz in [0.0, 0.02, 0.04, 0.07, 0.10]:
        qq, pe2, re2 = ik_pose(qq, pg + np.array([0, 0, dz]), Rd, iters=40)
        (mz2, _), (pen2, pk2) = check(qq)
        chain.append((dz, pe2, re2, mz2, pen2, pk2, qq))
        if pe2 > 0.006 or pen2 > 0 or mz2 < 1.042: ok = False
    jumps = max(max(abs(chain[k][6][j] - chain[k + 1][6][j]) for j in arm) for k in range(len(chain) - 1))
    print("cand s", s, "tilt", tilt, [(c[0], round(c[1], 4), round(c[2], 3), round(c[3], 4), round(c[4], 4), c[5]) for c in chain], "ok", ok, "jump", round(jumps, 3))
    if ok and jumps < 0.4: chosen = (s, tilt, chain); break
if chosen:
    s, tilt, chain = chosen; Rd = Rdes(s, tilt); qh = wf(chain[-1][6], OPEN)
    print("GRASP arm", {j[6:]: round(chain[0][6][j], 4) for j in arm})
    mzp, penp = path_check(q, qh); print("direct path minz %.4f cubepen %.4f" % (mzp, penp))
    route = None
    if mzp > 1.08 and penp < 0: route = [qh]
    else:
        qm, pem, _ = ik_pose(qh, pg + np.array([-0.15, 0, 0.15]), Rd, iters=60); qm = wf(qm, OPEN)
        m1 = path_check(q, qm); m2 = path_check(qm, qh); print("via mid", np.round(m1, 4), np.round(m2, 4), "pem", round(pem, 4))
        if min(m1[0], m2[0]) > 1.08 and max(m1[1], m2[1]) < 0: route = [qm, qh]
    if route:
        for k, qt in enumerate(route):
            obs = robot.move_joints({j: qt[j] for j in arm + th + ix}, 3.0 if k == len(route) - 1 else 2.5)
        qn = obs["joint_pos"]; T = kin.fk(qn, HL); pts = pts_of(qn)
        print("HOVER g", np.round(tf(T, g_local), 4), "target", np.round(pg + [0, 0, 0.10], 4), "rerr", round(float(np.linalg.norm(rot_err(T[:3, :3], Rd))), 3))
        u = pts["tpad"] - pts["ipad"]; print("pads", np.round(pts["tpad"], 4), np.round(pts["ipad"], 4), "sep", round(float(np.linalg.norm(u)), 4), "u", np.round(u / np.linalg.norm(u), 3))
        print("actual check", check(qn)); print("track err max", round(max(abs(qn[j] - qh[j]) for j in arm), 4))
        print("hover arm actual", {j[6:]: round(qn[j], 4) for j in arm}); print("cube now", obs["perceived_objects"].get("orange_cube"))
    else: print("NOT MOVING: path unsafe")
else: print("NOT MOVING: no feasible candidate")
print("CONST s", chosen[0] if chosen else None, "tilt", chosen[1] if chosen else None, "pg", np.round(pg, 4))
```

Output:
```
cube median [-0.0624 -0.1498  1.0633]
fk-obs right_index_DP 8e-05
fk-obs right_wrist_yaw_link 2e-05
fk-obs right_elbow_link 3e-05
valid {'thumb': ['MC', 'PP', 'DP'], 'index': ['PP', 'MP', 'DP'], 'middle': ['PP', 'MP', 'DP'], 'ring': ['PP', 'MP', 'DP'], 'pinky': ['MC', 'PP', 'MP', 'DP']}
sc 0.428 s -1 tilt 0.55 seed 2.6 perr 0.0015 rerr 0.132 minz 1.0637(ttip) pen 0.0053(middletip)
sc 0.428 s -1 tilt 0.55 seed None perr 0.0015 rerr 0.132 minz 1.0637(ttip) pen 0.0053(middletip)
sc 0.446 s -1 tilt 0.55 seed -0.5 perr 0.0003 rerr 0.145 minz 1.0629(ttip) pen 0.0059(middletip)
sc 0.504 s -1 tilt 0.80 seed -0.5 perr 0.0006 rerr 0.211 minz 1.0624(itip) pen 0.0056(middletip)
sc 0.507 s -1 tilt 0.80 seed None perr 0.0004 rerr 0.210 minz 1.0621(itip) pen 0.0058(middletip)
sc 0.507 s -1 tilt 0.80 seed 2.6 perr 0.0004 rerr 0.210 minz 1.0621(itip) pen 0.0058(middletip)
sc 0.555 s -1 tilt 0.30 seed -0.5 perr 0.0005 rerr 0.202 minz 1.0643(ttip) pen 0.0069(right_middle_DP)
sc 0.569 s -1 tilt 0.30 seed None perr 0.0005 rerr 0.195 minz 1.0646(ttip) pen 0.0073(right_middle_DP)
NOT MOVING: no feasible candidate
CONST s None tilt None pg [-0.0624 -0.1498  1.07  ]
```

## Turn 4

```python
import itertools
obs = robot.observe(); q = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]; H = HAND_JOINTS["right"]; th = H["thumb"]; ix = H["index"]; HL = "right_hand_C_MC"
P = np.array([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(20)])
cube = np.median(P, axis=0); cz = 1.06; print("cube median", np.round(cube, 4), "std", np.round(P.std(0), 4))
def tf(T, p): return T[:3, :3] @ np.asarray(p) + T[:3, 3]
def wf(qq, f): qq = dict(qq); qq.update(f); return qq
OPEN = {th[0]: 1.7, th[1]: 0.12, th[2]: -0.49, th[3]: 0.0, th[4]: 0.03, ix[0]: 0.3, ix[1]: 0.29, ix[2]: 0.3, ix[3]: 0.03}
g_local = np.array([0.08326, 0.00894, 0.12975]); tpad = np.array([0.01906, 0.00946, -0.00026]); ipad = np.array([0.01787, 0.00855, 0.00049])
u_local = np.array([0.483, 0.142, -0.864]); u_local /= np.linalg.norm(u_local); d_local = g_local / np.linalg.norm(g_local)
OF = ["middle", "ring", "pinky"]
def curl3(mcp, pip, dip):
    d = {}
    for f_ in OF:
        for n in H[f_]:
            v = mcp if n.endswith("MCP_FE") else pip if n.endswith("PIP") else dip if n.endswith("DIP") else None
            if v is not None:
                lo, hi = kin.limits[n]; d[n] = float(np.clip(v, lo, hi))
    return d
OTHERS = {"cur": {n: q[n] for f_ in OF for n in H[f_]}, "tuck": curl3(1.45, 1.6, 1.3), "tuck_mid": curl3(1.0, 1.6, 1.3),
          "half": curl3(0.6, 1.1, 0.8), "straight": curl3(0.1, 0.15, 0.1)}
LINKS = [HL, "right_wrist_yaw_link", "right_elbow_link", "right_thumb_MC", "right_thumb_PP", "right_thumb_DP", "right_pinky_MC"] + \
        [f"right_{f_}_{s_}" for f_ in ["index", "middle", "ring", "pinky"] for s_ in ["PP", "MP", "DP"]]
def pts_of(qq):
    out = {Lk: kin.position(qq, Lk) for Lk in LINKS}
    e, w = out["right_elbow_link"], out["right_wrist_yaw_link"]
    for a in (0.33, 0.66): out["fore%.2f" % a] = e + a * (w - e)
    for f_ in ["index", "pinky"]: out["palm_" + f_] = 0.5 * (out[HL] + out[f"right_{f_}_PP"])
    Tt, Ti = kin.fk(qq, "right_thumb_DP"), kin.fk(qq, "right_index_DP")
    out["tpad"] = tf(Tt, tpad); out["ipad"] = tf(Ti, ipad); out["ttip"] = tf(Tt, 1.5 * tpad); out["itip"] = tf(Ti, 1.5 * ipad)
    for f_ in OF:
        T = kin.fk(qq, f"right_{f_}_DP"); out[f_ + "pad"] = tf(T, ipad); out[f_ + "tip"] = tf(T, 1.5 * ipad)
    return out
PADS = {"tpad", "ipad", "ttip", "itip", "right_thumb_DP", "right_index_DP"}
def inside(p, m): return min(0.025 + m - abs(p[0] - cube[0]), 0.025 + m - abs(p[1] - cube[1]), cz + 0.025 + m - p[2])
def check(qq, m=0.008, mp=0.006):
    pts = pts_of(qq)
    tz = [(float(p[2]), k) for k, p in pts.items() if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45]
    mz = min(tz) if tz else (9.0, "none")
    pen = max((float(inside(p, mp if k in PADS else m)), k) for k, p in pts.items())
    return mz, pen
def path_check(qa, qb, n=30, m=0.03):
    mz, pen = 9.0, -1.0
    for a in np.linspace(0, 1, n):
        qq = {k: qa[k] + a * (qb[k] - qa[k]) for k in qa}
        for k, p in pts_of(qq).items():
            if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45: mz = min(mz, p[2])
            pen = max(pen, inside(p, m))
    return mz, pen
def frame(e1, d):
    e1 = e1 / np.linalg.norm(e1); e2 = d - d.dot(e1) * e1; e2 /= np.linalg.norm(e2); return np.column_stack([e1, e2, np.cross(e1, e2)])
L = frame(u_local, d_local)
def Rdes(s, tilt): return frame(np.array([0, s, 0.0]), np.array([np.cos(tilt), 0, -np.sin(tilt)])) @ L.T
def rot_err(R, Rd):
    Re = Rd @ R.T; ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v * (ang / (2 * np.sin(ang)) if np.sin(ang) > 1e-3 else 0.5)
def err(qq, pd, Rd, w):
    T = kin.fk(qq, HL); return np.concatenate([pd - tf(T, g_local), w * rot_err(T[:3, :3], Rd)])
def ik_pose(q0, pd, Rd, w=0.25, iters=80):
    qq = dict(q0)
    for it in range(iters):
        e = err(qq, pd, Rd, w)
        if np.linalg.norm(e) < 1e-3: break
        J = np.zeros((6, 7))
        for k, j in enumerate(arm):
            qd = dict(qq); qd[j] += 1e-4; J[:, k] = (e - err(qd, pd, Rd, w)) / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), e); dq *= min(1.0, 0.25 / (np.abs(dq).max() + 1e-9))
        for k, j in enumerate(arm):
            lo, hi = kin.limits[j]; qq[j] = float(np.clip(qq[j] + dq[k], lo + 0.01, hi - 0.01))
    s_, _ = kin.ik_position(qq, HL, pd, arm, offset=tuple(g_local)); qq.update(s_)
    for j in arm: qq[j] = float(np.clip(qq[j], *kin.limits[j]))
    T = kin.fk(qq, HL); return qq, np.linalg.norm(pd - tf(T, g_local)), np.linalg.norm(rot_err(T[:3, :3], Rd))
pg = np.array([cube[0], cube[1], cz + 0.010]); res = []
for s, tilt in itertools.product([1, -1], [0.3, 0.55, 0.8, 1.05, 1.3]):
    for seed in [None, 0.0 if s == 1 else 2.6, -0.5]:
        q0 = wf(q, OPEN)
        if seed is not None: q0[arm[4]] = seed
        Rd = Rdes(s, tilt); qg, pe, re = ik_pose(q0, pg, Rd)
        for on, od in OTHERS.items():
            (mz, mzk), (pen, penk) = check(wf(qg, od))
            sc = re + 20 * pe + 50 * max(0, 1.045 - mz) + 50 * max(0, pen)
            res.append((sc, s, tilt, seed, on, pe, re, mz, mzk, pen, penk, qg))
res.sort(key=lambda r: r[0])
for r in res[:10]: print("sc %.3f s %d tilt %.2f seed %s oth %s perr %.4f rerr %.3f minz %.4f(%s) pen %.4f(%s)" % r[:11])
DZ = [0.0, 0.015, 0.03, 0.05, 0.075, 0.10]; chosen = None; tried = set(); ntry = 0
for m in [0.008, 0.005]:
    for r in res:
        if ntry >= 10: break
        sc, s, tilt, seed, on, pe, re, mz, mzk, pen, penk, qg = r
        key = (m, s, tilt, on, round(qg[arm[4]], 2))
        if key in tried: continue
        tried.add(key); od = OTHERS[on]
        (mz, _), (pen, _) = check(wf(qg, od), m)
        if pe > 0.006 or mz < 1.042 or pen > 0: continue
        ntry += 1; Rd = Rdes(s, tilt); chain = []; qq = qg; ok = True
        for dz in DZ:
            qq, pe2, re2 = ik_pose(qq, pg + np.array([0, 0, dz]), Rd, iters=40)
            (mz2, _), (pen2, pk2) = check(wf(qq, od), m)
            chain.append((dz, pe2, re2, mz2, pen2, pk2, qq))
            if pe2 > 0.006 or pen2 > 0 or mz2 < 1.042: ok = False
        jumps = max(max(abs(chain[k][6][j] - chain[k + 1][6][j]) for j in arm) for k in range(len(chain) - 1))
        print("cand m", m, "s", s, "tilt", tilt, "oth", on, [(c[0], round(c[1], 4), round(c[2], 3), round(c[3], 4), round(c[4], 4), c[5]) for c in chain], "ok", ok, "jump", round(jumps, 3))
        if ok and jumps < 0.4: chosen = (s, tilt, on, m, chain); break
    if chosen: break
if chosen:
    s, tilt, on, m, chain = chosen; od = OTHERS[on]; Rd = Rdes(s, tilt)
    qh = wf(wf(chain[-1][6], OPEN), od); MOVEJ = arm + th + ix + list(od.keys())
    mzp, penp = path_check(q, qh); print("direct path minz %.4f cubepen %.4f" % (mzp, penp))
    route = None
    if mzp > 1.08 and penp < 0: route = [qh]
    else:
        qm, pem, _ = ik_pose(qh, pg + np.array([-0.15, 0, 0.15]), Rd, iters=60); qm = wf(wf(qm, OPEN), od)
        m1 = path_check(q, qm); m2 = path_check(qm, qh); print("via mid", np.round(m1, 4), np.round(m2, 4), "pem", round(pem, 4))
        if min(m1[0], m2[0]) > 1.08 and max(m1[1], m2[1]) < 0: route = [qm, qh]
    if route:
        for k, qt in enumerate(route):
            obs = robot.move_joints({j: qt[j] for j in MOVEJ}, 3.0 if k == len(route) - 1 else 2.5)
        qn = obs["joint_pos"]; T = kin.fk(qn, HL); pts = pts_of(qn)
        print("HOVER g", np.round(tf(T, g_local), 4), "target", np.round(pg + [0, 0, 0.10], 4), "rerr", round(float(np.linalg.norm(rot_err(T[:3, :3], Rd))), 3))
        u = pts["tpad"] - pts["ipad"]; print("pads", np.round(pts["tpad"], 4), np.round(pts["ipad"], 4), "sep", round(float(np.linalg.norm(u)), 4), "u", np.round(u / np.linalg.norm(u), 3))
        print("actual check", check(qn, m)); print("track err max", round(max(abs(qn[j] - qh[j]) for j in MOVEJ), 4))
        print("cube now", obs["perceived_objects"].get("orange_cube"))
    else: print("NOT MOVING: path unsafe")
    print("CHAIN_ARM =", [[round(c[6][j], 5) for j in arm] for c in chain])
    print("DZ", DZ, "s", s, "tilt", tilt, "margin", m, "pg", list(np.round(pg, 5)))
    print("OTHER", on, {k: round(v, 4) for k, v in od.items()})
else: print("NOT MOVING: no feasible candidate")
```

Output:
```
082
cand m 0.008 s -1 tilt 0.8 oth cur [(0.0, np.float64(0.0004), np.float64(0.217), 1.062, -0.0, 'ttip'), (0.015, np.float64(0.0012), np.float64(0.167), 1.0779, 0.0005, 'ttip'), (0.03, np.float64(0.0006), np.float64(0.136), 1.0917, -0.0007, 'ttip'), (0.05, np.float64(0.0017), np.float64(0.12), 1.1105, -0.0195, 'ttip'), (0.075, np.float64(0.0015), np.float64(0.114), 1.135, -0.044, 'ttip'), (0.1, np.float64(0.0012), np.float64(0.108), 1.1598, -0.0688, 'ttip')] ok False jump 0.082
cand m 0.008 s -1 tilt 0.8 oth tuck [(0.0, np.float64(0.0004), np.float64(0.217), 1.062, -0.0, 'ttip'), (0.015, np.float64(0.0012), np.float64(0.167), 1.0779, 0.0005, 'ttip'), (0.03, np.float64(0.0006), np.float64(0.136), 1.0917, -0.0007, 'ttip'), (0.05, np.float64(0.0017), np.float64(0.12), 1.1105, -0.0195, 'ttip'), (0.075, np.float64(0.0015), np.float64(0.114), 1.135, -0.044, 'ttip'), (0.1, np.float64(0.0012), np.float64(0.108), 1.1598, -0.0688, 'ttip')] ok False jump 0.082
cand m 0.008 s -1 tilt 0.8 oth tuck_mid [(0.0, np.float64(0.0004), np.float64(0.217), 1.062, -0.0, 'ttip'), (0.015, np.float64(0.0012), np.float64(0.167), 1.0779, 0.0005, 'ttip'), (0.03, np.float64(0.0006), np.float64(0.136), 1.0917, -0.0007, 'ttip'), (0.05, np.float64(0.0017), np.float64(0.12), 1.1105, -0.0195, 'ttip'), (0.075, np.float64(0.0015), np.float64(0.114), 1.135, -0.044, 'ttip'), (0.1, np.float64(0.0012), np.float64(0.108), 1.1598, -0.0688, 'ttip')] ok False jump 0.082
cand m 0.008 s -1 tilt 0.8 oth straight [(0.0, np.float64(0.0004), np.float64(0.217), 1.062, -0.0, 'ttip'), (0.015, np.float64(0.0012), np.float64(0.167), 1.0779, 0.0005, 'ttip'), (0.03, np.float64(0.0006), np.float64(0.136), 1.0917, -0.0007, 'ttip'), (0.05, np.float64(0.0017), np.float64(0.12), 1.1105, -0.0195, 'ttip'), (0.075, np.float64(0.0015), np.float64(0.114), 1.135, -0.044, 'ttip'), (0.1, np.float64(0.0012), np.float64(0.108), 1.1598, -0.0688, 'ttip')] ok False jump 0.082
cand m 0.008 s 1 tilt 0.3 oth tuck [(0.0, np.float64(0.0004), np.float64(0.245), 1.0485, -0.0002, 'ttip'), (0.015, np.float64(0.0017), np.float64(0.17), 1.0623, 0.0001, 'ttip'), (0.03, np.float64(0.0007), np.float64(0.124), 1.0758, -0.0092, 'ttip'), (0.05, np.float64(0.0019), np.float64(0.077), 1.0935, -0.0242, 'right_ring_MP'), (0.075, np.float64(0.002), np.float64(0.022), 1.1177, -0.0317, 'right_pinky_MP'), (0.1, np.float64(0.0006), np.float64(0.002), 1.1431, -0.0501, 'right_pinky_MP')] ok False jump 0.216
cand m 0.008 s 1 tilt 0.3 oth tuck_mid [(0.0, np.float64(0.0004), np.float64(0.245), 1.0466, -0.0002, 'ttip'), (0.015, np.float64(0.0017), np.float64(0.17), 1.0608, 0.0001, 'ttip'), (0.03, np.float64(0.0007), np.float64(0.124), 1.0741, -0.0092, 'ttip'), (0.05, np.float64(0.0019), np.float64(0.077), 1.0916, -0.0187, 'right_ring_MP'), (0.075, np.float64(0.002), np.float64(0.022), 1.1156, -0.0275, 'right_pinky_MP'), (0.1, np.float64(0.0006), np.float64(0.002), 1.1409, -0.0479, 'right_pinky_DP')] ok False jump 0.216
NOT MOVING: no feasible candidate
```

## Turn 5

```python
obs = robot.observe(); q = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]; H = HAND_JOINTS["right"]; th = H["thumb"]; ix = H["index"]; HL = "right_hand_C_MC"
P = np.array([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(20)])
cube = np.median(P, axis=0); cz = 1.06; print("cube median", np.round(cube, 4), "std", np.round(P.std(0), 4))
def tf(T, p): return T[:3, :3] @ np.asarray(p) + T[:3, 3]
def wf(qq, f): qq = dict(qq); qq.update(f); return qq
OPEN = {th[0]: 1.7, th[1]: 0.12, th[2]: -0.49, th[3]: 0.0, th[4]: 0.03, ix[0]: 0.3, ix[1]: 0.29, ix[2]: 0.3, ix[3]: 0.03}
g_local = np.array([0.08326, 0.00894, 0.12975]); tpad = np.array([0.01906, 0.00946, -0.00026]); ipad = np.array([0.01787, 0.00855, 0.00049])
u_local = np.array([0.483, 0.142, -0.864]); u_local /= np.linalg.norm(u_local); d_local = g_local / np.linalg.norm(g_local)
OF = ["middle", "ring", "pinky"]
LINKS = [HL, "right_wrist_yaw_link", "right_elbow_link", "right_thumb_MC", "right_thumb_PP", "right_thumb_DP", "right_pinky_MC"] + \
        [f"right_{f_}_{s_}" for f_ in ["index", "middle", "ring", "pinky"] for s_ in ["PP", "MP", "DP"]]
def pts_of(qq):
    out = {Lk: kin.position(qq, Lk) for Lk in LINKS}
    e, w = out["right_elbow_link"], out["right_wrist_yaw_link"]
    for a in (0.33, 0.66): out["fore%.2f" % a] = e + a * (w - e)
    for f_ in ["index", "pinky"]: out["palm_" + f_] = 0.5 * (out[HL] + out[f"right_{f_}_PP"])
    Tt, Ti = kin.fk(qq, "right_thumb_DP"), kin.fk(qq, "right_index_DP")
    out["tpad"] = tf(Tt, tpad); out["ipad"] = tf(Ti, ipad); out["ttip"] = tf(Tt, 1.5 * tpad); out["itip"] = tf(Ti, 1.5 * ipad)
    for f_ in OF:
        T = kin.fk(qq, f"right_{f_}_DP"); out[f_ + "pad"] = tf(T, ipad); out[f_ + "tip"] = tf(T, 1.5 * ipad)
    return out
PADS = {"tpad", "ipad", "ttip", "itip", "right_thumb_DP", "right_index_DP"}
ARMPTS = {"right_elbow_link", "fore0.33", "fore0.66", "right_wrist_yaw_link", HL}
def inside(p, m): return min(0.025 + m - abs(p[0] - cube[0]), 0.025 + m - abs(p[1] - cube[1]), cz + 0.025 + m - p[2])
def check(qq, m=0.005, mp=0.003):
    pts = pts_of(qq)
    tz = [(float(p[2]), k) for k, p in pts.items() if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45]
    mz = min(tz) if tz else (9.0, "none")
    pen = max((float(inside(p, mp if k in PADS else m)), k) for k, p in pts.items())
    return mz, pen
def path_check(qa, qb, n=30, m=0.025):
    mz, pen, body = 9.0, -1.0, 9.0
    for a in np.linspace(0, 1, n):
        qq = {k: qa[k] + a * (qb[k] - qa[k]) for k in qa}
        for k, p in pts_of(qq).items():
            if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45: mz = min(mz, p[2])
            pen = max(pen, inside(p, m))
            if k in ARMPTS and p[0] < -0.55: body = min(body, abs(p[1]))
    return mz, pen, body
def frame(e1, d):
    e1 = e1 / np.linalg.norm(e1); e2 = d - d.dot(e1) * e1; e2 /= np.linalg.norm(e2); return np.column_stack([e1, e2, np.cross(e1, e2)])
L = frame(u_local, d_local)
def Rdes(s, tilt): return frame(np.array([0, s, 0.0]), np.array([np.cos(tilt), 0, -np.sin(tilt)])) @ L.T
def rot_err(R, Rd):
    Re = Rd @ R.T; ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v * (ang / (2 * np.sin(ang)) if np.sin(ang) > 1e-3 else 0.5)
def err(qq, pd, Rd, w):
    T = kin.fk(qq, HL); return np.concatenate([pd - tf(T, g_local), w * rot_err(T[:3, :3], Rd)])
def ik_pose(q0, pd, Rd, w=0.25, iters=80):
    qq = dict(q0)
    for it in range(iters):
        e = err(qq, pd, Rd, w)
        if np.linalg.norm(e) < 1e-3: break
        J = np.zeros((6, 7))
        for k, j in enumerate(arm):
            qd = dict(qq); qd[j] += 1e-4; J[:, k] = (e - err(qd, pd, Rd, w)) / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), e); dq *= min(1.0, 0.25 / (np.abs(dq).max() + 1e-9))
        for k, j in enumerate(arm):
            lo, hi = kin.limits[j]; qq[j] = float(np.clip(qq[j] + dq[k], lo + 0.01, hi - 0.01))
    s_, _ = kin.ik_position(qq, HL, pd, arm, offset=tuple(g_local)); qq.update(s_)
    for j in arm: qq[j] = float(np.clip(qq[j], *kin.limits[j]))
    T = kin.fk(qq, HL); return qq, np.linalg.norm(pd - tf(T, g_local)), np.linalg.norm(rot_err(T[:3, :3], Rd))
pg = np.array([cube[0], cube[1], cz + 0.008]); DZ = [0.0, 0.015, 0.03, 0.05, 0.075, 0.10]
cands = []
for tilt in [0.8, 0.55, 1.05]:
    for seed in [None, 2.6, -0.5]:
        q0 = wf(q, OPEN)
        if seed is not None: q0[arm[4]] = seed
        qg, pe, re = ik_pose(q0, pg, Rdes(-1, tilt)); cands.append((re + 20 * pe, tilt, seed, pe, re, qg))
cands.sort(key=lambda c: c[0]); chosen = None; seen = []
for sc, tilt, seed, pe, re, qg in cands:
    if any(t0 == tilt and abs(qg[arm[4]] - r0) < 0.05 for t0, r0 in seen): continue
    seen.append((tilt, qg[arm[4]])); Rd = Rdes(-1, tilt); chain = []; qq = qg; ok = True
    for dz in DZ:
        qq, pe2, re2 = ik_pose(qq, pg + np.array([0, 0, dz]), Rd, iters=40)
        (mz2, mk), (pen2, pk) = check(qq)
        chain.append((dz, pe2, re2, mz2, mk, pen2, pk, qq))
        if pe2 > 0.006 or pen2 > 0 or mz2 < 1.045: ok = False
    jumps = max(max(abs(chain[k][7][j] - chain[k + 1][7][j]) for j in arm) for k in range(len(chain) - 1))
    print("cand tilt", tilt, "roll", round(qg[arm[4]], 2), [(c[0], round(c[1], 4), round(c[2], 3), round(c[3], 4), c[4][-6:], round(c[5], 4), c[6][-6:]) for c in chain], "ok", ok, "jump", round(jumps, 3))
    if ok and jumps < 0.4: chosen = (tilt, chain); break
if chosen:
    tilt, chain = chosen; Rd = Rdes(-1, tilt); qh = wf(chain[-1][7], OPEN); MOVEJ = arm + th + ix
    def okp(r): return r[0] > 1.065 and r[1] < 0 and r[2] > 0.12
    r0 = path_check(q, qh); print("direct path minz/pen/body", np.round(r0, 4))
    route = [qh] if okp(r0) else None
    if route is None:
        for off in [[-0.12, 0, 0.12], [-0.18, -0.05, 0.18]]:
            qm, pem, _ = ik_pose(qh, pg + np.array(off), Rd, iters=60); qm = wf(qm, OPEN)
            r1 = path_check(q, qm); r2 = path_check(qm, qh); print("via", off, np.round(r1, 4), np.round(r2, 4), "pem", round(pem, 4))
            if pem < 0.01 and okp(r1) and okp(r2): route = [qm, qh]; break
    if route:
        for qt in route: obs = robot.move_joints({j: qt[j] for j in MOVEJ}, 2.5)
        qn = dict(obs["joint_pos"]); terr = {j: qh[j] - qn[j] for j in arm}
        tgt = pg + np.array([0, 0, 0.10]); g1 = tf(kin.fk(qn, HL), g_local)
        print("track err", {j[6:]: round(v, 4) for j, v in terr.items()}); print("HOVER g", np.round(g1, 4), "tgt", np.round(tgt, 4), "err", round(float(np.linalg.norm(tgt - g1)), 4))
        comp = {j: 0.0 for j in arm}
        if max(abs(v) for v in terr.values()) > 0.01 and np.linalg.norm(tgt - g1) > 0.004:
            comp = terr; qc = {j: float(np.clip(qh[j] + terr[j], *kin.limits[j])) for j in arm}
            obs = robot.move_joints(qc, 1.0); qn = dict(obs["joint_pos"]); g1 = tf(kin.fk(qn, HL), g_local)
            print("after comp g", np.round(g1, 4), "err", round(float(np.linalg.norm(tgt - g1)), 4))
        pts = pts_of(qn); u = pts["tpad"] - pts["ipad"]
        print("pads", np.round(pts["tpad"], 4), np.round(pts["ipad"], 4), "sep", round(float(np.linalg.norm(u)), 4), "u", np.round(u / np.linalg.norm(u), 3))
        print("rerr", round(float(np.linalg.norm(rot_err(kin.fk(qn, HL)[:3, :3], Rd))), 3), "check", check(qn))
        print("cube now", obs["perceived_objects"].get("orange_cube"))
        print("COMP =", [round(comp[j], 5) for j in arm])
        log("hover", g=list(map(float, g1)), tilt=tilt)
    else: print("NOT MOVING: path unsafe")
    print("CHAIN_ARM =", [[round(c[7][j], 5) for j in arm] for c in chain])
    print("DZ", DZ, "tilt", tilt, "pg", list(np.round(pg, 5)))
else: print("NOT MOVING: no feasible candidate")
```

Output:
```
dian [-0.061  -0.1506  1.0588] std [0.0047 0.0045 0.0048]
cand tilt 0.55 roll -2.33 [(0.0, np.float64(0.0004), np.float64(0.162), 1.0612, 'ttip', 0.0006, 'dle_DP'), (0.015, np.float64(0.0014), np.float64(0.101), 1.0757, 'ttip', -0.0025, 'ttip'), (0.03, np.float64(0.0006), np.float64(0.059), 1.09, 'ttip', -0.002, 'ttip'), (0.05, np.float64(0.0018), np.float64(0.014), 1.1092, 'ttip', -0.0212, 'ttip'), (0.075, np.float64(0.0007), np.float64(0.002), 1.1337, 'ttip', -0.0457, 'ttip'), (0.1, np.float64(0.0005), np.float64(0.002), 1.1588, 'ttip', -0.0708, 'ttip')] ok False jump 0.307
cand tilt 0.55 roll 2.41 [(0.0, np.float64(0.0018), np.float64(0.147), 1.062, 'ttip', 0.0001, 'dle_DP'), (0.015, np.float64(0.0006), np.float64(0.102), 1.0757, 'ttip', -0.0022, 'ttip'), (0.03, np.float64(0.0018), np.float64(0.073), 1.0892, 'ttip', -0.0032, 'ttip'), (0.05, np.float64(0.0017), np.float64(0.049), 1.1083, 'ttip', -0.0203, 'ttip'), (0.075, np.float64(0.0008), np.float64(0.002), 1.1337, 'ttip', -0.0457, 'ttip'), (0.1, np.float64(0.0004), np.float64(0.001), 1.1589, 'ttip', -0.0709, 'ttip')] ok False jump 0.167
cand tilt 0.8 roll 2.38 [(0.0, np.float64(0.0004), np.float64(0.228), 1.0597, 'itip', -0.0011, 'dle_DP'), (0.015, np.float64(0.0014), np.float64(0.175), 1.0761, 'ttip', -0.0026, 'ttip'), (0.03, np.float64(0.0006), np.float64(0.144), 1.0899, 'ttip', -0.0024, 'ttip'), (0.05, np.float64(0.0016), np.float64(0.124), 1.1086, 'ttip', -0.0206, 'ttip'), (0.075, np.float64(0.0015), np.float64(0.117), 1.1331, 'ttip', -0.0451, 'ttip'), (0.1, np.float64(0.0013), np.float64(0.112), 1.1579, 'ttip', -0.0699, 'ttip')] ok True jump 0.084
direct path minz/pen/body [1.0284 0.0018 0.2387]
via [-0.12, 0, 0.12] [ 0.9907 -0.0445  0.2387] [ 1.1512 -0.0412  9.    ] pem 0.0001
via [-0.18, -0.05, 0.18] [ 1.0892 -0.1015  0.2387] [ 1.1579 -0.0479  0.3779] pem 0.0016
track err {'shoulder_pitch_joint': -0.0063, 'shoulder_roll_joint': -0.0011, 'shoulder_yaw_joint': -0.0004, 'elbow_joint': -0.0027, 'wrist_roll_joint': 0.0036, 'wrist_pitch_joint': 0.0048, 'wrist_yaw_joint': -0.0024}
HOVER g [-0.0624 -0.1525  1.1572] tgt [-0.061  -0.1506  1.168 ] err 0.0111
pads [-0.0667 -0.1857  1.1535] [-0.0664 -0.0976  1.1568] sep 0.0882 u [-0.004 -0.999 -0.038]
rerr 0.122 check ((1.1469984188784914, 'ttip'), (-0.058998418878491554, 'ttip'))
cube now {'position': [-0.0571, -0.151, 1.0629], 'size_m': 0.05, 'source': 'vision estimate (noisy)'}
COMP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
CHAIN_ARM = [[-1.45682, -0.2938, -0.94307, 1.36618, 2.27625, -0.25083, -1.08109], [-1.50723, -0.34286, -1.01515, 1.42489, 2.2027, -0.27366, -1.13822], [-1.54669, -0.37019, -1.05102, 1.44631, 2.15932, -0.31227, -1.17685], [-1.60807, -0.41185, -1.05121, 1.49307, 2.15056, -0.38002, -1.19], [-1.6901, -0.46326, -1.03039, 1.56229, 2.16063, -0.46401, -1.19], [-1.76365, -0.51038, -1.02455, 1.62787, 2.15369, -0.51607, -1.19]]
DZ [0.0, 0.015, 0.03, 0.05, 0.075, 0.1] tilt 0.8 pg [np.float64(-0.061), np.float64(-0.15065), np.float64(1.068)]
```

## Turn 6

```python
obs = robot.observe(); q = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]; H = HAND_JOINTS["right"]; th = H["thumb"]; ix = H["index"]; HL = "right_hand_C_MC"
P = np.array([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(30)])
cube = np.median(P, axis=0); cz = 1.06; cube0 = cube.copy(); print("cube median", np.round(cube, 4), "std", np.round(P.std(0), 4))
def tf(T, p): return T[:3, :3] @ np.asarray(p) + T[:3, 3]
def wf(qq, f): qq = dict(qq); qq.update(f); return qq
OPEN = {th[0]: 1.7, th[1]: 0.12, th[2]: -0.49, th[3]: 0.0, th[4]: 0.03, ix[0]: 0.3, ix[1]: 0.29, ix[2]: 0.3, ix[3]: 0.03}
REF = {th[0]: 1.87, th[1]: 0.27, th[2]: -0.49, th[3]: 0.0, th[4]: 0.03, ix[0]: 0.95, ix[1]: 0.29, ix[2]: 0.55, ix[3]: 0.03}
g_local = np.array([0.08326, 0.00894, 0.12975]); tpad = np.array([0.01906, 0.00946, -0.00026]); ipad = np.array([0.01787, 0.00855, 0.00049])
u_local = np.array([0.483, 0.142, -0.864]); u_local /= np.linalg.norm(u_local); d_local = g_local / np.linalg.norm(g_local)
OF = ["middle", "ring", "pinky"]
LINKS = [HL, "right_wrist_yaw_link", "right_elbow_link", "right_thumb_MC", "right_thumb_PP", "right_thumb_DP", "right_pinky_MC"] + \
        [f"right_{f_}_{s_}" for f_ in ["index", "middle", "ring", "pinky"] for s_ in ["PP", "MP", "DP"]]
def pts_of(qq):
    out = {Lk: kin.position(qq, Lk) for Lk in LINKS}
    e, w = out["right_elbow_link"], out["right_wrist_yaw_link"]
    for a in (0.33, 0.66): out["fore%.2f" % a] = e + a * (w - e)
    for f_ in ["index", "pinky"]: out["palm_" + f_] = 0.5 * (out[HL] + out[f"right_{f_}_PP"])
    Tt, Ti = kin.fk(qq, "right_thumb_DP"), kin.fk(qq, "right_index_DP")
    out["tpad"] = tf(Tt, tpad); out["ipad"] = tf(Ti, ipad); out["ttip"] = tf(Tt, 1.5 * tpad); out["itip"] = tf(Ti, 1.5 * ipad)
    for f_ in OF:
        T = kin.fk(qq, f"right_{f_}_DP"); out[f_ + "pad"] = tf(T, ipad); out[f_ + "tip"] = tf(T, 1.5 * ipad)
    return out
PADS = {"tpad", "ipad", "ttip", "itip", "right_thumb_DP", "right_index_DP"}
def inside(p, m, sh):
    c = cube + sh; return min(0.025 + m - abs(p[0] - c[0]), 0.025 + m - abs(p[1] - c[1]), cz + sh[2] + 0.025 + m - p[2])
def check(qq, sh=np.zeros(3), m=0.005, mp=0.003):
    pts = pts_of(qq)
    tz = [(float(p[2] - sh[2]), k) for k, p in pts.items() if -0.23 < p[0] < 0.31 and abs(p[1]) < 0.45]
    mz = min(tz) if tz else (9.0, "none")
    pen = max((float(inside(p, mp if k in PADS else m, sh)), k) for k, p in pts.items())
    return mz, pen
def frame(e1, d):
    e1 = e1 / np.linalg.norm(e1); e2 = d - d.dot(e1) * e1; e2 /= np.linalg.norm(e2); return np.column_stack([e1, e2, np.cross(e1, e2)])
L = frame(u_local, d_local)
def Rdes(s, tilt): return frame(np.array([0, s, 0.0]), np.array([np.cos(tilt), 0, -np.sin(tilt)])) @ L.T
def rot_err(R, Rd):
    Re = Rd @ R.T; ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v * (ang / (2 * np.sin(ang)) if np.sin(ang) > 1e-3 else 0.5)
def err(qq, pd, Rd, w):
    T = kin.fk(qq, HL); return np.concatenate([pd - tf(T, g_local), w * rot_err(T[:3, :3], Rd)])
def ik_pose(q0, pd, Rd, w=0.25, iters=80):
    qq = dict(q0)
    for it in range(iters):
        e = err(qq, pd, Rd, w)
        if np.linalg.norm(e) < 1e-3: break
        J = np.zeros((6, 7))
        for k, j in enumerate(arm):
            qd = dict(qq); qd[j] += 1e-4; J[:, k] = (e - err(qd, pd, Rd, w)) / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), e); dq *= min(1.0, 0.25 / (np.abs(dq).max() + 1e-9))
        for k, j in enumerate(arm):
            lo, hi = kin.limits[j]; qq[j] = float(np.clip(qq[j] + dq[k], lo + 0.01, hi - 0.01))
    s_, _ = kin.ik_position(qq, HL, pd, arm, offset=tuple(g_local)); qq.update(s_)
    for j in arm: qq[j] = float(np.clip(qq[j], *kin.limits[j]))
    T = kin.fk(qq, HL); return qq, np.linalg.norm(pd - tf(T, g_local)), np.linalg.norm(rot_err(T[:3, :3], Rd))
def g_of(qq): return tf(kin.fk(qq, HL), g_local)
def seg_ok(qa, qb, sh, n=8):
    mzw, penw = 9.0, -1.0
    for a in np.linspace(0, 1, n):
        qq = {k: qa[k] + a * (qb.get(k, qa[k]) - qa[k]) for k in qa}
        (mz, _), (pen, _) = check(qq, sh); mzw = min(mzw, mz); penw = max(penw, pen)
    return mzw, penw
# Diagnostic: where does the hover error come from?
CH = [-1.76365, -0.51038, -1.02455, 1.62787, 2.15369, -0.51607, -1.19]
print("hover g meas", np.round(g_of(q), 4), "g if arm tracked exactly", np.round(g_of(wf(q, dict(zip(arm, CH)))), 4), "old tgt [-0.061 -0.1507 1.168]", "waist_pitch", round(q["waist_pitch_joint"], 4))
tilt = 0.8; Rd = Rdes(-1, tilt); pg = np.array([cube[0], cube[1], cz + 0.008])
bias = np.zeros(3); ok = True; qn = q
for dz in [0.05, 0.02, 0.0]:
    tgt = pg + np.array([0, 0, dz])
    for it in range(3):
        qm = dict(robot.observe()["joint_pos"])
        qc, pe, re = ik_pose(qm, tgt + bias, Rd, iters=60)
        mzw, penw = seg_ok(qm, qc, bias); jump = max(abs(qc[j] - qm[j]) for j in arm)
        print("dz %.3f it %d bias %s perr %.4f rerr %.3f seg minz %.4f pen %.4f jump %.3f" % (dz, it, np.round(bias, 4), pe, re, mzw, penw, jump))
        if pe > 0.006 or mzw < 1.045 or penw > 0 or jump > 0.35:
            ok = False; print("ABORT step: unsafe plan"); break
        obs = robot.move_joints({j: qc[j] for j in arm}, 1.5 if it == 0 else 1.0)
        qn = dict(obs["joint_pos"]); g = g_of(qn); e = tgt - g
        print("   reached g", np.round(g, 4), "tgt", np.round(tgt, 4), "err", np.round(e, 4), "actual check", check(qn))
        if np.linalg.norm(e) < 0.003: break
        bias = bias + e
        if np.linalg.norm(bias) > 0.025: bias *= 0.025 / np.linalg.norm(bias)
    if not ok: break
    Pc = np.array([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(7)]); cnow = np.median(Pc, axis=0)
    print("   cube now", np.round(cnow, 4), "moved", round(float(np.linalg.norm(cnow[:2] - cube0[:2])), 4))
    if np.linalg.norm(cnow[:2] - cube0[:2]) > 0.015: ok = False; print("ABORT: cube moved"); break
pts = pts_of(qn); g = g_of(qn); tp, ip_ = pts["tpad"], pts["ipad"]; u = tp - ip_
print("FINAL g", np.round(g, 4), "pg", np.round(pg, 4), "err", round(float(np.linalg.norm(pg - g)), 4), "ok", ok)
print("tpad", np.round(tp, 4), "ipad", np.round(ip_, 4), "sep", round(float(np.linalg.norm(u)), 4), "u", np.round(u / np.linalg.norm(u), 3))
print("thumb clear %.4f index clear %.4f padz-cz %.4f padx-cx %.4f" % ((cube[1] - 0.025) - tp[1], ip_[1] - (cube[1] + 0.025), (tp[2] + ip_[2]) / 2 - cz, (tp[0] + ip_[0]) / 2 - cube[0]))
print("final check", check(qn), "rerr", round(float(np.linalg.norm(rot_err(kin.fk(qn, HL)[:3, :3], Rd))), 3))
for a in np.linspace(0, 1, 11):
    f = {k: OPEN[k] + a * (REF[k] - OPEN[k]) for k in REF}; qq = wf(qn, f)
    a_, b_ = tf(kin.fk(qq, "right_thumb_DP"), tpad), tf(kin.fk(qq, "right_index_DP"), ipad)
    print("close a %.1f sep %.4f mid-cube %s" % (a, np.linalg.norm(a_ - b_), np.round((a_ + b_) / 2 - np.array([cube[0], cube[1], cz]), 4)))
print("GRASP_ARM =", [round(qn[j], 5) for j in arm], "BIAS", list(np.round(bias, 4)))
log("descend", ok=ok, g=list(map(float, g)), bias=list(map(float, bias)))
```

Output:
```
cube median [-0.0615 -0.1502  1.0585] std [0.006  0.006  0.0044]
hover g meas [-0.0624 -0.1525  1.1572] g if arm tracked exactly [-0.0596 -0.1516  1.1629] old tgt [-0.061 -0.1507 1.168] waist_pitch 0.3716
dz 0.050 it 0 bias [0. 0. 0.] perr 0.0015 rerr 0.116 seg minz 1.1078 pen -0.0198 jump 0.131
   reached g [-0.0639 -0.1521  1.112 ] tgt [-0.0615 -0.1502  1.118 ] err [0.0024 0.002  0.006 ] actual check ((1.1021972926726922, 'ttip'), (-0.014197292672692319, 'ttip'))
dz 0.050 it 1 bias [0.0024 0.002  0.006 ] perr 0.0014 rerr 0.116 seg minz 1.0962 pen -0.0082 jump 0.019
   reached g [-0.0615 -0.1499  1.118 ] tgt [-0.0615 -0.1502  1.118 ] err [-0.     -0.0002 -0.    ] actual check ((1.1082777020322816, 'ttip'), (-0.02027770203228174, 'ttip'))
   cube now [-0.0585 -0.1506  1.0613] moved 0.003
dz 0.020 it 0 bias [0.0024 0.002  0.006 ] perr 0.0007 rerr 0.145 seg minz 1.0795 pen -0.0023 jump 0.113
   reached g [-0.0628 -0.1486  1.0888] tgt [-0.0615 -0.1502  1.088 ] err [ 0.0013 -0.0015 -0.0008] actual check ((1.0799229421161827, 'ttip'), (-0.0008047154119612231, 'ttip'))
   cube now [-0.0589 -0.1502  1.0581] moved 0.0026
dz 0.000 it 0 bias [0.0024 0.002  0.006 ] perr 0.0018 rerr 0.189 seg minz 1.0611 pen -0.0026 jump 0.153
   reached g [-0.0636 -0.1486  1.0698] tgt [-0.0615 -0.1502  1.068 ] err [ 0.0021 -0.0015 -0.0018] actual check ((1.0617115372102588, 'ttip'), (-0.001118535685832752, 'ttip'))
dz 0.000 it 1 bias [0.0044 0.0005 0.0042] perr 0.0017 rerr 0.216 seg minz 1.0575 pen 0.0006 jump 0.109
ABORT step: unsafe plan
FINAL g [-0.0636 -0.1486  1.0698] pg [-0.0615 -0.1502  1.068 ] err 0.0031 ok False
tpad [-0.0689 -0.1818  1.0675] ipad [-0.0653 -0.0937  1.066 ] sep 0.0881 u [-0.04  -0.999  0.016]
thumb clear 0.0066 index clear 0.0314 padz-cz 0.0067 padx-cx -0.0056
final check ((1.0617115372102588, 'ttip'), (-0.001118535685832752, 'ttip')) rerr 0.186
close a 0.0 sep 0.0883 mid-cube [-0.0054  0.0124  0.0071]
close a 0.1 sep 0.0795 mid-cube [-0.0042  0.01    0.0074]
close a 0.2 sep 0.0706 mid-cube [-0.0033  0.0076  0.0079]
close a 0.3 sep 0.0617 mid-cube [-0.0026  0.0052  0.0086]
close a 0.4 sep 0.0527 mid-cube [-0.0022  0.0027  0.0094]
close a 0.5 sep 0.0438 mid-cube [-0.002   0.0003  0.0103]
close a 0.6 sep 0.0349 mid-cube [-0.0021 -0.0021  0.0114]
close a 0.7 sep 0.0260 mid-cube [-0.0025 -0.0044  0.0126]
close a 0.8 sep 0.0173 mid-cube [-0.0032 -0.0066  0.0139]
close a 0.9 sep 0.0086 mid-cube [-0.004  -0.0087  0.0154]
close a 1.0 sep 0.0000 mid-cube [-0.0052 -0.0107  0.017 ]
GRASP_ARM = [-1.504, -0.317, -1.2493, 1.4189, 1.9697, -0.2454, -1.1202] BIAS [np.float64(0.0044), np.float64(0.0005), np.float64(0.0042)]
```

# Latest observation

```json
{"sim_time": 13.5, "perceived_objects": {"orange_cube": {"position": [-0.0674, -0.1543, 1.0607], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4916, 0.2309, 1.1066], "right_hand_C_MC": [-0.1737, -0.1945, 1.1678], "left_thumb_DP": [-0.3698, 0.2501, 1.0981], "left_index_DP": [-0.3591, 0.2536, 1.0629], "left_middle_DP": [-0.3667, 0.242, 1.0452], "left_ring_DP": [-0.3734, 0.2275, 1.0273], "left_pinky_DP": [-0.3762, 0.2088, 1.0316], "right_thumb_DP": [-0.0861, -0.1868, 1.0789], "right_index_DP": [-0.0832, -0.0903, 1.0737], "right_middle_DP": [-0.0776, -0.1246, 1.0936], "right_ring_DP": [-0.0735, -0.1109, 1.1112], "right_pinky_DP": [-0.0636, -0.1149, 1.1272], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6471, -0.0187, 1.4459], "left_elbow_link": [-0.7651, 0.1781, 1.1502], "right_elbow_link": [-0.4208, -0.2143, 1.2786], "left_wrist_yaw_link": [-0.5297, 0.2204, 1.1486], "right_wrist_yaw_link": [-0.2001, -0.2391, 1.1944]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9292, 0.0215, -0.3531, 0.1068], "right_hand_C_MC": [0.7568, -0.3967, 0.025, -0.5189]}, "joint_pos": {"waist_yaw_joint": 0.0, "waist_roll_joint": -0.0005, "waist_pitch_joint": 0.3712, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0331, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.504, "right_shoulder_roll_joint": -0.317, "right_shoulder_yaw_joint": -1.2493, "right_elbow_joint": 1.4189, "right_wrist_roll_joint": 1.9697, "right_wrist_pitch_joint": -0.2454, "right_wrist_yaw_joint": -1.1202, "right_index_MCP_FE": 0.3005, "right_index_MCP_AA": 0.2875, "right_index_PIP": 0.3001, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4483, "right_middle_MCP_AA": 0.3031, "right_middle_PIP": 1.3854, "right_middle_DIP": 1.3497, "right_pinky_CMC": 0.0998, "right_pinky_MCP_FE": 0.1007, "right_pinky_MCP_AA": 0.298, "right_pinky_PIP": 1.5499, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.1005, "right_ring_MCP_AA": 0.2979, "right_ring_PIP": 1.5499, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.6943, "right_thumb_CMC_AA": 0.1217, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0008, "right_thumb_IP": 0.03}}
```
