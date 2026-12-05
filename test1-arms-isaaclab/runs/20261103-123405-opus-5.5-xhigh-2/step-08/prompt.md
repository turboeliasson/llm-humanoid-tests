# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 8 of at most 20.

(Turns 1-1 are omitted; their effects are in the observation.)

# Your earlier turns

## Turn 2

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]
H = "right_hand_C_MC"
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("cube", np.round(cube, 4))

def fing(tc, tca, tm, tma, ti, im, ia, ip, idp):
    return {"right_thumb_CMC_FE": tc, "right_thumb_CMC_AA": tca, "right_thumb_MCP_FE": tm,
            "right_thumb_MCP_AA": tma, "right_thumb_IP": ti, "right_index_MCP_FE": im,
            "right_index_MCP_AA": ia, "right_index_PIP": ip, "right_index_DIP": idp}

closed = fing(1.87, 0.27, -0.49, 0.0, 0.03, 0.95, 0.29, 0.55, 0.03)
cands = {"A": fing(1.20, 0.27, -0.49, 0.0, 0.03, 0.35, 0.29, 0.20, 0.03),
         "B": fing(0.90, 0.27, -0.49, 0.0, 0.03, 0.15, 0.29, 0.10, 0.03),
         "C": fing(1.50, 0.27, -0.49, 0.0, 0.03, 0.55, 0.29, 0.30, 0.03)}

T0 = kin.fk(q0, H); R0, p0 = T0[:3, :3], T0[:3, 3]
def tips_local(fc):
    qq = dict(q0); qq.update(fc)
    t = R0.T @ (kin.position(qq, "right_thumb_DP") - p0)
    i = R0.T @ (kin.position(qq, "right_index_DP") - p0)
    return t, i
def blend(a, b, s):
    return {j: a[j] + s * (b[j] - a[j]) for j in a}

tc_, ic_ = tips_local(closed)
dc = np.linalg.norm(ic_ - tc_); dcontact = 0.05 + dc
print("closed DP dist", round(dc, 4), "contact dist", round(dcontact, 4))
info = {}
for k, fc in cands.items():
    best = None
    for s in np.linspace(0, 1, 41):
        t, i = tips_local(blend(fc, closed, s)); d = np.linalg.norm(i - t)
        if best is None or abs(d - dcontact) < abs(best[1] - dcontact):
            best = (s, d, (t + i) / 2, (i - t) / max(d, 1e-6))
    t, i = tips_local(fc); dopen = np.linalg.norm(i - t)
    info[k] = (dopen, best)
    print(k, "open d", round(dopen, 4), "contact s", round(best[0], 3), "d", round(best[1], 4),
          "mid_l", np.round(best[2], 4), "axis_l", np.round(best[3], 3), "openmid_l", np.round((t + i) / 2, 4))
ok_c = [k for k in ["C", "A", "B"] if info[k][0] >= dcontact + 0.025]
ck = ok_c[0] if ok_c else max(info, key=lambda k: info[k][0])
fopen = cands[ck]; s_c, d_c, G_l, ax_l = info[ck][1]
pp = np.array(PALM_POINT["right"]); app_l = pp - (pp @ ax_l) * ax_l; app_l /= np.linalg.norm(app_l)
print("chosen", ck, "s_c", round(s_c, 3), "G_l", list(np.round(G_l, 4)), "ax_l", list(np.round(ax_l, 4)), "app_l", list(np.round(app_l, 4)))

lims = np.array([kin.limits[j] for j in arm])
xcur = np.array([q0[j] for j in arm])
def pose_of(x, fc):
    qq = dict(q0); qq.update(fc); qq.update({j: float(x[i]) for i, j in enumerate(arm)})
    return kin.fk(qq, H), qq
def res(x, tgt, d_des, a_des, fc):
    T, _ = pose_of(x, fc); R = T[:3, :3]
    return np.concatenate([30 * (T[:3, 3] + R @ G_l - tgt), R @ app_l - d_des, R @ ax_l - a_des, 0.01 * (x - xcur)])
def opt(xs, tgt, d_des, a_des, fc, iters=60):
    x = xs.copy(); lam = 1e-2; r = res(x, tgt, d_des, a_des, fc); c = r @ r
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for i in range(7):
            dx = np.zeros(7); dx[i] = 1e-5
            J[:, i] = (res(x + dx, tgt, d_des, a_des, fc) - r) / 1e-5
        step = -np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ r)
        xn = np.clip(x + step, lims[:, 0] + 0.02, lims[:, 1] - 0.02)
        rn = res(xn, tgt, d_des, a_des, fc); cn = rn @ rn
        if cn < c: x, r, c = xn, rn, cn; lam = max(lam * 0.5, 1e-5)
        else: lam *= 5
    return x, c
def deg(a, b): return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
chk = ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP", "right_hand_C_MC", "right_wrist_yaw_link"]
def minz(qq):
    w = 9.0
    for l in chk:
        p = kin.position(qq, l)
        if -0.26 < p[0] < 0.34 and -0.48 < p[1] < 0.48: w = min(w, p[2])
    return w

gz = max(cube[2], 1.06) + 0.005
tgt = np.array([cube[0], cube[1], gz])
qik, _ = kin.ik_position(q0, H, tgt, arm, offset=PALM_POINT["right"])
xik = np.array([qik[j] for j in arm])
sols = []
for sgn in (-1.0, 1.0):
    a_des = np.array([0, sgn, 0.0]); prev = None
    for th in (85, 70, 55, 40):
        t = np.radians(th); d_des = np.array([np.cos(t), 0, -np.sin(t)])
        starts = [xcur, xik] + ([prev] if prev is not None else [])
        best = None
        for xs in starts:
            x, c = opt(xs, tgt, d_des, a_des, fopen)
            if best is None or c < best[1]: best = (x, c)
        x = best[0]; prev = x
        T, qq = pose_of(x, blend(fopen, closed, s_c)); R = T[:3, :3]
        pe = np.linalg.norm(T[:3, 3] + R @ G_l - tgt)
        ae, xe = deg(R @ app_l, d_des), deg(R @ ax_l, a_des)
        clr = minz(qq); jd = float(np.linalg.norm(x - xcur))
        sols.append((sgn, th, x, pe, ae, xe, clr, jd))
        print("sgn", sgn, "th", th, "pe", round(pe, 4), "ae", round(ae, 1), "xe", round(xe, 1), "clr", round(clr, 4), "jd", round(jd, 2))
valid = [s for s in sols if s[3] < 0.006 and s[4] < 10 and s[5] < 10 and s[6] > 1.045]
if not valid:
    print("NO valid grasp orientation; not moving")
else:
    valid.sort(key=lambda s: (-s[1], s[7]))
    sgn, th, xg, pe, ae, xe, clr, jd = valid[0]
    print("CHOSEN sgn", sgn, "th", th, "grasp arm", [round(v, 4) for v in xg])
    t = np.radians(th); d_des = np.array([np.cos(t), 0, -np.sin(t)]); a_des = np.array([0, sgn, 0.0])
    tpre = tgt + np.array([0, 0, 0.12])
    xp, _ = opt(xg, tpre, d_des, a_des, fopen, 80)
    T, _ = pose_of(xp, fopen); R = T[:3, :3]
    pe2 = np.linalg.norm(T[:3, 3] + R @ G_l - tpre)
    qa = dict(q0); qa.update(fopen)
    pmin = 9.0
    for a in np.linspace(0, 1, 15):
        qq = dict(qa); qq.update({j: xcur[i] + a * (xp[i] - xcur[i]) for i, j in enumerate(arm)})
        pmin = min(pmin, minz(qq))
    print("pregrasp arm", [round(v, 4) for v in xp], "pe", round(pe2, 4), "path minz", round(pmin, 3))
    if pe2 < 0.008 and pmin > 1.09:
        obs = robot.move_joints(fopen, 0.8)
        obs = robot.move_joints({j: float(xp[i]) for i, j in enumerate(arm)}, 2.5)
        qn = obs["joint_pos"]; T = kin.fk(qn, H); R = T[:3, :3]
        print("actual G", np.round(T[:3, 3] + R @ G_l, 4), "target", np.round(tpre, 4))
        print("actual app", np.round(R @ app_l, 3), "axis", np.round(R @ ax_l, 3))
        print("actual arm", {j: round(qn[j], 4) for j in arm})
        for l in chk: print(l, np.round(obs["bodies"][l], 4))
        print("cube now", obs["perceived_objects"].get("orange_cube"))
    else:
        print("pregrasp move skipped")
```

Output:
```
cube [-0.0615 -0.1532  1.0596]
closed DP dist 0.0277 contact dist 0.0777
A open d 0.0903 contact s 0.225 d 0.0775 mid_l [0.0594 0.0264 0.1272] axis_l [-0.418 -0.469  0.778] openmid_l [0.0523 0.0311 0.1305]
B open d 0.1066 contact s 0.425 d 0.0778 mid_l [0.0593 0.0276 0.127 ] axis_l [-0.399 -0.499  0.769] openmid_l [0.0381 0.0396 0.1334]
C open d 0.0695 contact s 0.0 d 0.0695 mid_l [0.0626 0.0214 0.1256] axis_l [-0.432 -0.379  0.818] openmid_l [0.0626 0.0214 0.1256]
chosen B s_c 0.425 G_l [np.float64(0.0593), np.float64(0.0276), np.float64(0.127)] ax_l [np.float64(-0.3992), np.float64(-0.4994), np.float64(0.769)] app_l [np.float64(0.7895), np.float64(0.2393), np.float64(0.5652)]
sgn -1.0 th 85 pe 0.0023 ae 37.3 xe 17.6 clr 1.0529 jd 3.17
sgn -1.0 th 70 pe 0.0024 ae 22.4 xe 18.8 clr 1.0559 jd 3.23
sgn -1.0 th 55 pe 0.0042 ae 14.4 xe 16.3 clr 1.0536 jd 3.16
sgn -1.0 th 40 pe 0.0047 ae 13.3 xe 14.2 clr 1.0455 jd 3.08
sgn 1.0 th 85 pe 0.0077 ae 44.2 xe 26.3 clr 1.0658 jd 2.93
sgn 1.0 th 70 pe 0.007 ae 34.5 xe 21.0 clr 1.067 jd 2.99
sgn 1.0 th 55 pe 0.0061 ae 25.4 xe 16.4 clr 1.0665 jd 3.07
sgn 1.0 th 40 pe 0.005 ae 17.2 xe 12.9 clr 1.0645 jd 3.19
NO valid grasp orientation; not moving
```

## Turn 3

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]
H = "right_hand_C_MC"
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
cz = max(cube[2], 1.06)
print("cube", np.round(cube, 4))

def fing(tc, tca, tm, tma, ti, im, ia, ip, idp):
    return {"right_thumb_CMC_FE": tc, "right_thumb_CMC_AA": tca, "right_thumb_MCP_FE": tm,
            "right_thumb_MCP_AA": tma, "right_thumb_IP": ti, "right_index_MCP_FE": im,
            "right_index_MCP_AA": ia, "right_index_PIP": ip, "right_index_DIP": idp}
def blend(a, b, s): return {j: a[j] + s * (b[j] - a[j]) for j in a}
closed = fing(1.87, 0.27, -0.49, 0.0, 0.03, 0.95, 0.29, 0.55, 0.03)
fopen = fing(0.90, 0.27, -0.49, 0.0, 0.03, 0.15, 0.29, 0.10, 0.03)

T0 = kin.fk(q0, H); R0, p0 = T0[:3, :3], T0[:3, 3]
FL = ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]
def local_pts(fc):
    qq = dict(q0); qq.update(fc)
    return {l: R0.T @ (kin.position(qq, l) - p0) for l in FL}
best = None
for s in np.linspace(0, 1, 41):
    L = local_pts(blend(fopen, closed, s)); d = np.linalg.norm(L["right_index_DP"] - L["right_thumb_DP"])
    if best is None or abs(d - 0.0777) < abs(best[1] - 0.0777): best = (s, d, L)
s_c, d_c, Lc = best
G_l = (Lc["right_thumb_DP"] + Lc["right_index_DP"]) / 2
ax_l = Lc["right_index_DP"] - Lc["right_thumb_DP"]; ax_l = ax_l / np.linalg.norm(ax_l)
app_l = G_l - (G_l @ ax_l) * ax_l; app_l = app_l / np.linalg.norm(app_l)
Lo = local_pts(fopen)
Lo["C_MC"] = np.zeros(3)
Lo["wrist"] = R0.T @ (kin.position(q0, "right_wrist_yaw_link") - p0)
for l in FL:
    for f in (0.35, 0.7):
        Lo[f"{l}_{f}"] = Lo[l] * f
print("s_c", round(s_c, 3), "d_c", round(d_c, 4), "G_l", np.round(G_l, 4), "ax_l", np.round(ax_l, 3), "app_l", np.round(app_l, 3))
print("open local:", {k[6:]: list(np.round(v, 3)) for k, v in Lo.items() if k in FL})

lims = np.array([kin.limits[j] for j in arm])
xcur = np.array([q0[j] for j in arm])
def Tof(x):
    qq = dict(q0); qq.update({j: float(x[i]) for i, j in enumerate(arm)})
    return kin.fk(qq, H)
tgt = np.array([cube[0], cube[1], cz + 0.008])
def mkbox(m, mt):
    return (np.array([cube[0] - 0.025 - m, cube[1] - 0.025 - m, 1.03]),
            np.array([cube[0] + 0.025 + m, cube[1] + 0.025 + m, cz + 0.025 + mt]))
BOX = mkbox(0.01, 0.01)
def pen_terms(P, zmin=1.052, box=BOX):
    tz, dp = [], []
    for k, p in P.items():
        t = 0.0
        if -0.24 < p[0] < 0.32 and -0.46 < p[1] < 0.46: t = max(0.0, zmin - p[2])
        tz.append(t)
        dp.append(max(0.0, min(np.min(p - box[0]), np.min(box[1] - p))))
    return np.array(tz), np.array(dp)
def geo(x):
    T = Tof(x); R = T[:3, :3]; o = T[:3, 3]
    return R, o, o + R @ G_l, R @ ax_l, R @ app_l, {k: o + R @ v for k, v in Lo.items()}
def res(x, n):
    R, o, G, a, ap, P = geo(x)
    perp = a[1] if n == "x" else a[0]
    tz, dp = pen_terms(P)
    return np.concatenate([30 * (G - tgt), [1.5 * a[2], 1.5 * perp, 0.7 * max(0.0, ap[2] + 0.2)],
                           60 * tz, 60 * dp, 0.01 * (x - xcur)])
def opt(f, xs, iters=50):
    x = xs.copy(); lam = 1e-2; r = f(x); c = r @ r
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for i in range(7):
            dx = np.zeros(7); dx[i] = 1e-5
            J[:, i] = (f(x + dx) - r) / 1e-5
        step = -np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ r)
        xn = np.clip(x + step, lims[:, 0] + 0.02, lims[:, 1] - 0.02)
        rn = f(xn); cn = rn @ rn
        if cn < c: x, r, c = xn, rn, cn; lam = max(lam * 0.5, 1e-5)
        else: lam *= 5
        if c < 1e-7: break
    return x, c

def inreg(p): return -0.24 < p[0] < 0.32 and -0.46 < p[1] < 0.46
def evaluate(x, n):
    R, o, G, a, ap, P = geo(x)
    pe = float(np.linalg.norm(G - tgt))
    tilt = float(np.degrees(np.arcsin(min(1.0, abs(a[2])))))
    ah = np.hypot(a[0], a[1]); perp = a[1] if n == "x" else a[0]
    yaw = float(np.degrees(np.arcsin(min(1.0, abs(perp) / max(ah, 1e-6)))))
    qq = dict(q0); qq.update(fopen); qq.update({j: float(x[i]) for i, j in enumerate(arm)})
    real = {l: kin.position(qq, l) for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]}
    allp = dict(P); allp.update({"real_" + k: v for k, v in real.items()})
    clr = min([p[2] for p in allp.values() if inreg(p)], default=9.0)
    _, dp = pen_terms(allp)
    return dict(pe=pe, tilt=tilt, yaw=yaw, clr=float(clr), intr=float(dp.max()), apz=float(ap[2]),
                jd=float(np.linalg.norm(x - xcur)))

qik, _ = kin.ik_position(q0, H, tgt, arm, offset=PALM_POINT["right"])
xik = np.array([qik[j] for j in arm])
iwr = arm.index("right_wrist_roll_joint")
starts = [xcur, xik]
for dr in (-1.57, -3.0, 1.0):
    xs = xik.copy(); xs[iwr] = np.clip(xs[iwr] + dr, lims[iwr, 0] + 0.02, lims[iwr, 1] - 0.02); starts.append(xs)
sols = []
for n in ("y", "x"):
    for si, xs in enumerate(starts):
        x, c = opt(lambda z: res(z, n), xs)
        ev = evaluate(x, n)
        sols.append((n, si, x, ev))
        print("n", n, "start", si, {k: round(v, 4) for k, v in ev.items()})
valid = [s for s in sols if s[3]["pe"] < 0.005 and s[3]["tilt"] < 10 and s[3]["yaw"] < 10
         and s[3]["clr"] > 1.048 and s[3]["intr"] < 0.002 and s[3]["apz"] < 0.1]
if not valid:
    bestinv = min(sols, key=lambda s: s[3]["pe"] * 100 + s[3]["tilt"] / 10 + s[3]["yaw"] / 10)
    print("NO valid grasp; best invalid", bestinv[0], bestinv[1], [round(v, 4) for v in bestinv[2]])
else:
    valid.sort(key=lambda s: s[3]["jd"])
    n, si, xg, ev = valid[0]
    print("CHOSEN normal", n, "start", si, "grasp arm", [round(float(v), 4) for v in xg])
    Rg = geo(xg)[0]
    tpre = tgt + np.array([0, 0, 0.12])
    def resp(x):
        R, o, G, a, ap, P = geo(x)
        return np.concatenate([30 * (G - tpre), 1.0 * (R - Rg).ravel(), 0.01 * (x - xg)])
    xp, _ = opt(resp, xg, 60)
    Rp, op, Gp, ap_, _, _ = geo(xp)
    pe2 = float(np.linalg.norm(Gp - tpre))
    rerr = float(np.degrees(np.arccos(np.clip((np.trace(Rp.T @ Rg) - 1) / 2, -1, 1))))
    BIG = mkbox(0.02, 0.03)
    pmin, pint = 9.0, 0.0
    for a in np.linspace(0, 1, 16):
        xi = xcur + a * (xp - xcur)
        R, o, G, ax, ap, P = geo(xi)
        qq = dict(q0); qq.update({j: float(xi[i]) for i, j in enumerate(arm)})
        P["elbow"] = kin.position(qq, "right_elbow_link")
        pmin = min(pmin, min([p[2] for p in P.values() if inreg(p)], default=9.0))
        pint = max(pint, pen_terms(P, box=BIG)[1].max())
    print("pregrasp arm", [round(float(v), 4) for v in xp], "pe", round(pe2, 4), "rot err deg", round(rerr, 2),
          "path minz", round(pmin, 3), "path cube intr", round(pint, 4))
    log("grasp_plan", normal=n, xg=[float(v) for v in xg], xp=[float(v) for v in xp], tgt=list(map(float, tgt)))
    if pe2 < 0.008 and rerr < 5 and pmin > 1.10 and pint < 1e-4:
        obs = robot.move_joints(fopen, 0.8)
        obs = robot.move_joints({j: float(xp[i]) for i, j in enumerate(arm)}, 2.5)
        qn = obs["joint_pos"]; T = kin.fk(qn, H); R = T[:3, :3]
        print("actual G", np.round(T[:3, 3] + R @ G_l, 4), "target", np.round(tpre, 4))
        print("actual axis", np.round(R @ ax_l, 3), "app", np.round(R @ app_l, 3))
        print("actual arm", {j: round(qn[j], 4) for j in arm})
        for l in FL + [H, "right_wrist_yaw_link"]: print(l, np.round(obs["bodies"][l], 4))
        print("cube now", obs["perceived_objects"].get("orange_cube"))
    else:
        print("pregrasp move skipped")
```

Output:
```
cube [-0.0563 -0.1492  1.0687]
s_c 0.425 d_c 0.0778 G_l [0.0593 0.0276 0.127 ] ax_l [-0.399 -0.499  0.769] app_l [0.643 0.445 0.623]
open local: {'thumb_DP': [np.float64(0.061), np.float64(0.071), np.float64(0.097)], 'index_DP': [np.float64(0.015), np.float64(0.008), np.float64(0.17)], 'middle_DP': [np.float64(0.05), np.float64(-0.006), np.float64(0.131)], 'ring_DP': [np.float64(0.037), np.float64(-0.024), np.float64(0.135)], 'pinky_DP': [np.float64(0.041), np.float64(-0.042), np.float64(0.129)]}
n y start 0 {'pe': 0.0048, 'tilt': 4.1846, 'yaw': 9.4295, 'clr': 1.0595, 'intr': 0.0003, 'apz': -0.5414, 'jd': 2.8462}
n y start 1 {'pe': 0.0047, 'tilt': 4.1614, 'yaw': 9.3856, 'clr': 1.0595, 'intr': 0.0003, 'apz': -0.5442, 'jd': 2.806}
n y start 2 {'pe': 0.0122, 'tilt': 7.0775, 'yaw': 8.5252, 'clr': 1.0539, 'intr': 0.0023, 'apz': -0.3889, 'jd': 3.1933}
n y start 3 {'pe': 0.0122, 'tilt': 7.169, 'yaw': 8.1976, 'clr': 1.0555, 'intr': 0.0019, 'apz': -0.4208, 'jd': 3.824}
n y start 4 {'pe': 0.0209, 'tilt': 8.9316, 'yaw': 3.6586, 'clr': 1.054, 'intr': 0.0047, 'apz': -0.3431, 'jd': 2.7373}
n x start 0 {'pe': 0.0146, 'tilt': 56.1735, 'yaw': 86.3609, 'clr': 1.0492, 'intr': 0.0021, 'apz': -0.3297, 'jd': 3.3504}
n x start 1 {'pe': 0.0034, 'tilt': 6.9712, 'yaw': 0.7754, 'clr': 1.0678, 'intr': 0.0005, 'apz': -0.9808, 'jd': 3.4301}
n x start 2 {'pe': 0.0035, 'tilt': 7.3036, 'yaw': 0.7443, 'clr': 1.0678, 'intr': 0.0004, 'apz': -0.9812, 'jd': 4.0701}
n x start 3 {'pe': 0.0035, 'tilt': 7.3305, 'yaw': 0.7413, 'clr': 1.0678, 'intr': 0.0004, 'apz': -0.9812, 'jd': 4.4}
n x start 4 {'pe': 0.0034, 'tilt': 6.9765, 'yaw': 0.7683, 'clr': 1.0678, 'intr': 0.0005, 'apz': -0.9807, 'jd': 3.428}
CHOSEN normal y start 1 grasp arm [-1.388, -0.315, -0.7778, 1.4449, 2.0817, 0.3099, -0.8746]
pregrasp arm [-1.8843, -0.676, -0.7089, 2.2482, 1.9841, 0.3325, -0.6439] pe 0.0 rot err deg 0.0 path minz 0.993 path cube intr 0.0
pregrasp move skipped
```

## Turn 4

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"])
arm = ARM_JOINTS["right"]
H = "right_hand_C_MC"
samp = []
for _ in range(10):
    o = robot.observe(); po = o["perceived_objects"].get("orange_cube")
    if po: samp.append(po["position"])
samp = np.array(samp)
prev = np.array([[-0.0654, -0.1525, 1.0549], [-0.0665, -0.1495, 1.0564], [-0.0615, -0.1532, 1.0596],
                 [-0.0563, -0.1492, 1.0687], [-0.0632, -0.1474, 1.058]])
uniq = np.unique(np.round(samp, 5), axis=0) if len(samp) else np.zeros((0, 3))
cube = np.vstack([uniq, prev]).mean(0); cz = 1.06
print("samples", len(samp), "unique", len(uniq), "cube mean", np.round(cube, 4))

def fing(tc, tca, tm, tma, ti, im, ia, ip, idp):
    return {"right_thumb_CMC_FE": tc, "right_thumb_CMC_AA": tca, "right_thumb_MCP_FE": tm,
            "right_thumb_MCP_AA": tma, "right_thumb_IP": ti, "right_index_MCP_FE": im,
            "right_index_MCP_AA": ia, "right_index_PIP": ip, "right_index_DIP": idp,
            "right_middle_MCP_FE": 0.10, "right_middle_MCP_AA": 0.30, "right_middle_PIP": 1.55, "right_middle_DIP": 1.2}
def blend(a, b, s): return {j: a[j] + s * (b[j] - a[j]) for j in a}
closed = fing(1.87, 0.27, -0.49, 0.0, 0.03, 0.95, 0.29, 0.55, 0.03)
fopen = fing(0.90, 0.27, -0.49, 0.0, 0.03, 0.15, 0.29, 0.10, 0.03)
T0 = kin.fk(q0, H); R0, p0 = T0[:3, :3], T0[:3, 3]
FL = ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]
def local_pts(fc):
    qq = dict(q0); qq.update(fc)
    return {l: R0.T @ (kin.position(qq, l) - p0) for l in FL}
best = None
for s in np.linspace(0, 1, 81):
    L = local_pts(blend(fopen, closed, s)); d = np.linalg.norm(L["right_index_DP"] - L["right_thumb_DP"])
    if best is None or abs(d - 0.0777) < abs(best[1] - 0.0777): best = (s, d, L)
s_c, d_c, Lc = best
G_l = (Lc["right_thumb_DP"] + Lc["right_index_DP"]) / 2
ax_l = Lc["right_index_DP"] - Lc["right_thumb_DP"]; ax_l = ax_l / np.linalg.norm(ax_l)
app_l = G_l - (G_l @ ax_l) * ax_l; app_l = app_l / np.linalg.norm(app_l)
Lo = local_pts(fopen); Lo["C_MC"] = np.zeros(3)
Lo["wrist"] = R0.T @ (kin.position(q0, "right_wrist_yaw_link") - p0)
for l in FL:
    for f in (0.35, 0.7): Lo[f"{l}_{f}"] = Lo[l] * f
print("s_c", round(s_c, 3), "G_l", np.round(G_l, 4), "ax_l", np.round(ax_l, 3), "middle_open_l", np.round(Lo["right_middle_DP"], 3))

lims = np.array([kin.limits[j] for j in arm]); xcur = np.array([q0[j] for j in arm])
def Tof(x):
    qq = dict(q0); qq.update({j: float(x[i]) for i, j in enumerate(arm)}); return kin.fk(qq, H)
tgt = np.array([cube[0], cube[1], cz + 0.012])
def mkbox(m, mt):
    return (np.array([cube[0] - 0.025 - m, cube[1] - 0.025 - m, 1.03]), np.array([cube[0] + 0.025 + m, cube[1] + 0.025 + m, cz + 0.025 + mt]))
BOX = mkbox(0.01, 0.01); BIG = mkbox(0.025, 0.035)
def inreg(p): return -0.24 < p[0] < 0.32 and -0.46 < p[1] < 0.46
def pen(p, box): return max(0.0, min(np.min(p - box[0]), np.min(box[1] - p)))
def geo(x):
    T = Tof(x); R = T[:3, :3]; o = T[:3, 3]
    return R, o, o + R @ G_l, R @ ax_l, R @ app_l, {k: o + R @ v for k, v in Lo.items()}
def res(x, n):
    R, o, G, a, ap, P = geo(x); perp = a[1] if n == "x" else a[0]
    tz = [max(0.0, 1.052 - p[2]) if inreg(p) else 0.0 for p in P.values()]
    dp = [pen(p, BOX) for p in P.values()]
    extra = [0.25 * (ap[2] + 1.0)] if n == "x" else []
    return np.concatenate([30 * (G - tgt), [1.5 * a[2], 1.5 * perp, 0.7 * max(0.0, ap[2] + 0.2)], extra,
                           60 * np.array(tz), 60 * np.array(dp), 0.01 * (x - xcur)])
def opt(f, xs, iters=50):
    x = xs.copy(); lam = 1e-2; r = f(x); c = r @ r
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for i in range(7):
            dx = np.zeros(7); dx[i] = 1e-5; J[:, i] = (f(x + dx) - r) / 1e-5
        step = -np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ r)
        xn = np.clip(x + step, lims[:, 0] + 0.02, lims[:, 1] - 0.02); rn = f(xn); cn = rn @ rn
        if cn < c: x, r, c = xn, rn, cn; lam = max(lam * 0.5, 1e-5)
        else: lam *= 5
        if c < 1e-7: break
    return x, c
def evaluate(x, n):
    R, o, G, a, ap, P = geo(x)
    ah = np.hypot(a[0], a[1]); perp = a[1] if n == "x" else a[0]
    qq = dict(q0); qq.update(fopen); qq.update({j: float(x[i]) for i, j in enumerate(arm)})
    allp = dict(P); allp.update({"r_" + l: kin.position(qq, l) for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]})
    return dict(pe=float(np.linalg.norm(G - tgt)), tilt=float(np.degrees(np.arcsin(min(1.0, abs(a[2]))))),
                yaw=float(np.degrees(np.arcsin(min(1.0, abs(perp) / max(ah, 1e-6))))),
                clr=float(min([p[2] for p in allp.values() if inreg(p)], default=9.0)),
                intr=float(max(pen(p, BOX) for p in allp.values())), apz=float(ap[2]))
qik, _ = kin.ik_position(q0, H, tgt, arm, offset=PALM_POINT["right"])
xik = np.array([qik[j] for j in arm])
sols = []
for n in ("x", "y"):
    for si, xs in enumerate([xik, xcur]):
        x, c = opt(lambda z: res(z, n), xs); ev = evaluate(x, n); sols.append((n, si, x, ev))
        print("n", n, "start", si, {k: round(v, 4) for k, v in ev.items()})
valid = [s for s in sols if s[3]["pe"] < 0.005 and s[3]["tilt"] < 10 and s[3]["yaw"] < 10
         and s[3]["clr"] > 1.048 and s[3]["intr"] < 0.002 and s[3]["apz"] < 0.1]
vx = [s for s in valid if s[3]["apz"] < -0.8]
pool = sorted(vx if vx else valid, key=lambda s: s[3]["pe"] + 0.001 * (s[3]["tilt"] + s[3]["yaw"]))
if not pool:
    print("NO valid grasp; not moving")
else:
    n, si, xg, ev = pool[0]; Rg = geo(xg)[0]
    print("CHOSEN", n, si, "xg", [round(float(v), 5) for v in xg])
    def rot_err(R): return float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1))))
    def solve_pose(Gt, xs, iters=60):
        def f(x):
            R, o, G, a, ap, P = geo(x); return np.concatenate([30 * (G - Gt), (R - Rg).ravel(), 0.01 * (x - xs)])
        x, _ = opt(f, xs, iters); R, o, G, *_ = geo(x)
        return x, float(np.linalg.norm(G - Gt)), rot_err(R)
    HEAD = np.array(obs["bodies"]["head_pitch_link"])
    def seg_check(xa, xb, nn=24, cube_box=True):
        mz, ci, bx, ey, hd = 9.0, 0.0, 9.0, -9.0, 9.0
        for t in np.linspace(0, 1, nn):
            xi = xa + t * (xb - xa); R, o, G, a, ap, P = geo(xi)
            qq = dict(q0); qq.update({j: float(xi[i]) for i, j in enumerate(arm)})
            el = kin.position(qq, "right_elbow_link")
            armp = [el, el + 0.33 * (P["wrist"] - el), el + 0.67 * (P["wrist"] - el)]
            for p in list(P.values()) + armp:
                if inreg(p): mz = min(mz, p[2])
                if cube_box: ci = max(ci, pen(p, BIG))
            for p in P.values(): bx = min(bx, p[0]); hd = min(hd, np.linalg.norm(p - HEAD))
            ey = max(ey, el[1])
        return dict(minz=round(mz, 3), cube=round(ci, 4), bodyx=round(bx, 3), elby=round(ey, 3), headd=round(hd, 3))
    def seg_ok(c): return c["minz"] > 1.10 and c["cube"] < 1e-6 and c["bodyx"] > -0.62 and c["elby"] < -0.12 and c["headd"] > 0.16
    tpre = tgt + np.array([0, 0, 0.12])
    xP, peP, rP = solve_pose(tpre, xg, 80)
    print("xP", [round(float(v), 5) for v in xP], "pe", round(peP, 4), "rot", round(rP, 2))
    cd = seg_check(xP, xg, cube_box=False)
    dint = max(pen(p, mkbox(0.003, 0.003)) for t in np.linspace(0, 1, 12) for p in geo(xP + t * (xg - xP))[5].values())
    print("descent check", cd, "cube-contact intr", round(dint, 4))
    plan = None; nfail = 0
    for bx_ in (-0.30, -0.26, -0.34, -0.22):
        for bz in (1.30, 1.36, 1.24):
            for by in (cube[1], -0.22):
                Bt = np.array([bx_, by, bz]); xB, peB, rB = solve_pose(Bt, xP, 60)
                if peB > 0.01 or rB > 5: continue
                c1 = seg_check(xcur, xB); c2 = seg_check(xB, xP)
                if seg_ok(c1) and seg_ok(c2): plan = (Bt, xB, c1, c2); break
                if nfail < 6: print("fail B", np.round(Bt, 3), c1, c2); nfail += 1
            if plan: break
        if plan: break
    if not plan:
        print("NO safe transit plan; not moving")
    else:
        Bt, xB, c1, c2 = plan
        print("PLAN B", np.round(Bt, 3), "xB", [round(float(v), 5) for v in xB], "seg1", c1, "seg2", c2)
        log("transit_plan", xg=[float(v) for v in xg], xP=[float(v) for v in xP], xB=[float(v) for v in xB], tgt=list(map(float, tgt)))
        def rep(o, Gt, name, xc):
            qn = o["joint_pos"]; T = kin.fk(qn, H); R = T[:3, :3]; G = T[:3, 3] + R @ G_l
            e = float(np.linalg.norm(G - Gt))
            print(name, "G", np.round(G, 4), "target", np.round(Gt, 4), "err", round(e, 4), "rot err", round(rot_err(R), 2))
            print("  joint err", [round(qn[j] - float(xc[i]), 4) for i, j in enumerate(arm)])
            return e
        obs = robot.move_joints(fopen, 0.8)
        obs = robot.move_joints({j: float(xB[i]) for i, j in enumerate(arm)}, 3.0)
        eB = rep(obs, Bt, "at B", xB)
        if eB < 0.03:
            obs = robot.move_joints({j: float(xP[i]) for i, j in enumerate(arm)}, 2.5)
            rep(obs, tpre, "at P", xP)
        else:
            print("B error too large; stopping before pregrasp")
        for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]: print(l, np.round(obs["bodies"][l], 4))
        print("cube now", obs["perceived_objects"].get("orange_cube"))
    print("tgt", [round(float(v), 4) for v in tgt])
```

Output:
```
samples 10 unique 10 cube mean [-0.061  -0.1506  1.0603]
s_c 0.425 G_l [0.0593 0.0276 0.127 ] ax_l [-0.399 -0.499  0.769] middle_open_l [ 0.036 -0.004  0.141]
n x start 0 {'pe': 0.005, 'tilt': 5.5991, 'yaw': 1.063, 'clr': 1.064, 'intr': 0.0, 'apz': -0.9899}
n x start 1 {'pe': 0.0026, 'tilt': 6.2215, 'yaw': 1.7033, 'clr': 1.0599, 'intr': 0.0, 'apz': -0.9665}
n y start 0 {'pe': 0.0037, 'tilt': 6.6778, 'yaw': 20.3721, 'clr': 1.0506, 'intr': 0.0, 'apz': -0.1749}
n y start 1 {'pe': 0.0037, 'tilt': 4.7244, 'yaw': 8.7279, 'clr': 1.0539, 'intr': 0.0, 'apz': -0.5459}
CHOSEN x 1 xg [-1.62176, -0.10008, -1.48298, 1.37938, 2.598, -0.24235, 0.16371]
xP [-2.03684, 0.07399, -1.98299, 0.77736, 2.00131, -0.556, -0.01452] pe 0.0066 rot 1.48
descent check {'minz': np.float64(1.06), 'cube': 0.0, 'bodyx': np.float64(-0.186), 'elby': np.float64(-0.078), 'headd': np.float64(0.489)} cube-contact intr 0.0
fail B [-0.3  -0.22  1.24] {'minz': 9.0, 'cube': 0.0, 'bodyx': np.float64(-0.544), 'elby': np.float64(0.019), 'headd': np.float64(0.291)} {'minz': np.float64(1.182), 'cube': 0.0, 'bodyx': np.float64(-0.423), 'elby': np.float64(0.019), 'headd': np.float64(0.291)}
fail B [-0.26 -0.22  1.24] {'minz': np.float64(1.223), 'cube': 0.0, 'bodyx': np.float64(-0.544), 'elby': np.float64(0.006), 'headd': np.float64(0.323)} {'minz': np.float64(1.182), 'cube': 0.0, 'bodyx': np.float64(-0.383), 'elby': np.float64(0.006), 'headd': np.float64(0.323)}
fail B [-0.34 -0.22  1.24] {'minz': 9.0, 'cube': 0.0, 'bodyx': np.float64(-0.544), 'elby': np.float64(0.03), 'headd': np.float64(0.262)} {'minz': np.float64(1.182), 'cube': 0.0, 'bodyx': np.float64(-0.457), 'elby': np.float64(0.03), 'headd': np.float64(0.262)}
fail B [-0.22  -0.151  1.24 ] {'minz': np.float64(1.211), 'cube': 0.0, 'bodyx': np.float64(-0.544), 'elby': np.float64(0.031), 'headd': np.float64(0.329)} {'minz': np.float64(1.182), 'cube': 0.0, 'bodyx': np.float64(-0.343), 'elby': np.float64(0.031), 'headd': np.float64(0.329)}
fail B [-0.22 -0.22  1.24] {'minz': np.float64(1.212), 'cube': 0.0, 'bodyx': np.float64(-0.544), 'elby': np.float64(-0.009), 'headd': np.float64(0.337)} {'minz': np.float64(1.182), 'cube': 0.0, 'bodyx': np.float64(-0.343), 'elby': np.float64(-0.009), 'headd': np.float64(0.357)}
NO safe transit plan; not moving
tgt [-0.061, -0.1506, 1.072]
```

## Turn 5

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"]); arm = ARM_JOINTS["right"]; H = "right_hand_C_MC"
samp = []
for _ in range(20):
    po = robot.observe()["perceived_objects"].get("orange_cube")
    if po: samp.append(po["position"])
samp = np.array(samp); m4 = np.array([-0.061, -0.1506, 1.0603])
cube = (samp.sum(0) + 15 * m4) / (len(samp) + 15) if len(samp) else m4; cz = 1.06
print("samples", len(samp), "cube", np.round(cube, 4))
def fing(tc, tca, tm, tma, ti, im, ia, ip, idp):
    return {"right_thumb_CMC_FE": tc, "right_thumb_CMC_AA": tca, "right_thumb_MCP_FE": tm, "right_thumb_MCP_AA": tma,
            "right_thumb_IP": ti, "right_index_MCP_FE": im, "right_index_MCP_AA": ia, "right_index_PIP": ip, "right_index_DIP": idp,
            "right_middle_MCP_FE": 0.10, "right_middle_MCP_AA": 0.30, "right_middle_PIP": 1.55, "right_middle_DIP": 1.2}
def blend(a, b, s): return {j: a[j] + s * (b[j] - a[j]) for j in a}
closed = fing(1.87, 0.27, -0.49, 0.0, 0.03, 0.95, 0.29, 0.55, 0.03)
fopen = fing(0.90, 0.27, -0.49, 0.0, 0.03, 0.15, 0.29, 0.10, 0.03)
T0 = kin.fk(q0, H); R0, p0 = T0[:3, :3], T0[:3, 3]
FL = ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]
def local_pts(fc):
    qq = dict(q0); qq.update(fc); return {l: R0.T @ (kin.position(qq, l) - p0) for l in FL}
best = None
for s in np.linspace(0, 1, 81):
    L = local_pts(blend(fopen, closed, s)); d = np.linalg.norm(L["right_index_DP"] - L["right_thumb_DP"])
    if best is None or abs(d - 0.0777) < abs(best[1] - 0.0777): best = (s, d, L)
s_c, d_c, Lc = best
G_l = (Lc["right_thumb_DP"] + Lc["right_index_DP"]) / 2
ax_l = Lc["right_index_DP"] - Lc["right_thumb_DP"]; ax_l /= np.linalg.norm(ax_l)
app_l = G_l - (G_l @ ax_l) * ax_l; app_l /= np.linalg.norm(app_l)
Lo = local_pts(fopen); Lo["C_MC"] = np.zeros(3); Lo["wrist"] = R0.T @ (kin.position(q0, "right_wrist_yaw_link") - p0)
for l in FL:
    for f in (0.35, 0.7): Lo[f"{l}_{f}"] = Lo[l] * f
lims = np.array([kin.limits[j] for j in arm]); xcur = np.array([q0[j] for j in arm])
def qa(x):
    qq = dict(q0); qq.update({j: float(x[i]) for i, j in enumerate(arm)}); return qq
def geo(x):
    T = kin.fk(qa(x), H); R = T[:3, :3]; o = T[:3, 3]
    return R, o, o + R @ G_l, R @ ax_l, R @ app_l, {k: o + R @ v for k, v in Lo.items()}
def elb(x): return kin.position(qa(x), "right_elbow_link")
tgt = np.array([cube[0], cube[1], cz + 0.012])
def mkbox(m, mt): return (np.array([cube[0] - 0.025 - m, cube[1] - 0.025 - m, 1.03]), np.array([cube[0] + 0.025 + m, cube[1] + 0.025 + m, cz + 0.025 + mt]))
BOX = mkbox(0.01, 0.01); BIG = mkbox(0.025, 0.035); TOUCH = mkbox(0.003, 0.003)
def inreg(p): return -0.24 < p[0] < 0.32 and -0.46 < p[1] < 0.46
def pen(p, box): return max(0.0, min(np.min(p - box[0]), np.min(box[1] - p)))
def res(x, n, ep):
    R, o, G, a, ap, P = geo(x); perp = a[1] if n == "x" else a[0]
    tz = [max(0.0, 1.052 - p[2]) if inreg(p) else 0.0 for p in P.values()]; dp = [pen(p, BOX) for p in P.values()]
    r = [30 * (G - tgt), [1.5 * a[2], 1.5 * perp, 0.7 * max(0.0, ap[2] + 0.2), 0.25 * (ap[2] + 1.0)], 60 * np.array(tz), 60 * np.array(dp), 0.01 * (x - xcur)]
    if ep: r.append([3.0 * max(0.0, elb(x)[1] + 0.15)])
    return np.concatenate(r)
def opt(f, xs, iters=50):
    x = xs.copy(); lam = 1e-2; r = f(x); c = r @ r
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for i in range(7):
            dx = np.zeros(7); dx[i] = 1e-5; J[:, i] = (f(x + dx) - r) / 1e-5
        step = -np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ r)
        xn = np.clip(x + step, lims[:, 0] + 0.02, lims[:, 1] - 0.02); rn = f(xn); cn = rn @ rn
        if cn < c: x, r, c = xn, rn, cn; lam = max(lam * 0.5, 1e-5)
        else: lam *= 5
    return x, c
def evaluate(x, n):
    R, o, G, a, ap, P = geo(x); ah = np.hypot(a[0], a[1]); perp = a[1] if n == "x" else a[0]
    qq = qa(x); qq.update(fopen)
    allp = dict(P); allp.update({"r_" + l: kin.position(qq, l) for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]})
    e = elb(x)
    return dict(pe=float(np.linalg.norm(G - tgt)), tilt=float(np.degrees(np.arcsin(min(1.0, abs(a[2]))))),
                yaw=float(np.degrees(np.arcsin(min(1.0, abs(perp) / max(ah, 1e-6))))),
                clr=float(min([p[2] for p in allp.values() if inreg(p)], default=9.0)),
                intr=float(max(pen(p, BOX) for p in allp.values())), apz=float(ap[2]), elx=float(e[0]), ely=float(e[1]), elz=float(e[2]))
qik, _ = kin.ik_position(q0, H, tgt, arm, offset=PALM_POINT["right"]); xik = np.array([qik[j] for j in arm])
cands = []
for ep in (True, False):
    for n in ("x", "y"):
        for si, xs in enumerate([xik, xcur]):
            x, c = opt(lambda z: res(z, n, ep), xs); ev = evaluate(x, n); cands.append((ep, n, si, x, ev))
            print("ep", ep, "n", n, "s", si, {k: round(v, 3) for k, v in ev.items()})
valid = [c for c in cands if c[4]["pe"] < 0.005 and c[4]["tilt"] < 10 and c[4]["yaw"] < 10 and c[4]["clr"] > 1.048 and c[4]["intr"] < 0.002 and c[4]["apz"] < 0.1]
vx = [c for c in valid if c[4]["apz"] < -0.8]; valid = vx if vx else valid
valid.sort(key=lambda c: (not c[0], c[4]["pe"] + 0.001 * (c[4]["tilt"] + c[4]["yaw"])))
TA = np.array(obs["bodies"]["torso_link"]); HEAD = np.array(obs["bodies"]["head_pitch_link"])
TB = np.array([HEAD[0] - 0.02, 0.0, HEAD[2] - 0.07]); HT = HEAD + np.array([0.03, 0.0, 0.12])
def dsg(p, a, b):
    ab = b - a; t = np.clip((p - a) @ ab / (ab @ ab), 0, 1); return float(np.linalg.norm(p - a - t * ab))
def seg_check(xa, xb, nn=24, cbox=BIG):
    mz, ci, tor, hd, my = 9.0, 0.0, 9.0, 9.0, -9.0
    for t in np.linspace(0, 1, nn):
        xi = xa + t * (xb - xa); R, o, G, a, ap, P = geo(xi); el = elb(xi)
        hp_ = list(P.values()); armp = [el + s * (P["wrist"] - el) for s in (0.0, 0.33, 0.67)]
        for p in hp_ + armp:
            if inreg(p): mz = min(mz, p[2])
            tor = min(tor, dsg(p, TA, TB)); hd = min(hd, dsg(p, HEAD, HT)); my = max(my, p[1])
        for p in hp_: ci = max(ci, pen(p, cbox))
    return dict(minz=round(float(mz), 3), cube=round(float(ci), 4), torso=round(tor, 3), head=round(hd, 3), maxy=round(float(my), 3))
def safe(c, mz): return c["minz"] > mz and c["cube"] < 1e-6 and c["torso"] > 0.18 and c["head"] > 0.16 and c["maxy"] < 0.08
def rot_err(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1))))
def solve_pose(Gt, xs, Rg, iters=60):
    def f(x):
        R, o, G, a, ap, P = geo(x); return np.concatenate([30 * (G - Gt), (R - Rg).ravel(), 0.01 * (x - xs)])
    x, _ = opt(f, xs, iters); R, o, G, *_ = geo(x); return x, float(np.linalg.norm(G - Gt)), rot_err(R, Rg)
plan = None
for (ep, n, si, xg, ev) in valid[:4]:
    Rg = geo(xg)[0]; ws = [xg]; hs = [0.0]
    for h in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
        x, pe, r = solve_pose(tgt + np.array([0, 0, h]), ws[-1], Rg, 50)
        if pe > 0.005 or r > 3 or np.max(np.abs(x - ws[-1])) > 0.5: break
        ws.append(x); hs.append(h)
    if hs[-1] < 0.08: print("cand", ep, n, si, "descent only to", hs[-1]); continue
    dc = [seg_check(ws[i + 1], ws[i], 8, TOUCH) for i in range(len(ws) - 1)]
    dsafe = all(safe(c, 1.05) for c in dc)
    print("cand", ep, n, si, "P height", hs[-1], "descent safe", dsafe, dc[0], dc[-1])
    if not dsafe: continue
    xP = ws[-1]; tpre = tgt + np.array([0, 0, hs[-1]])
    c0 = seg_check(xcur, xP); print("  direct", c0)
    if safe(c0, 1.10): plan = (ep, n, si, xg, Rg, ws, hs, None, None, xP, tpre); break
    for bx_ in (-0.30, -0.26, -0.34, -0.22):
        for bz in (1.30, 1.36, 1.24):
            for by in (cube[1], -0.22):
                Bt = np.array([bx_, by, bz]); xB, peB, rB = solve_pose(Bt, xP, Rg, 60)
                if peB > 0.01 or rB > 5: continue
                c1 = seg_check(xcur, xB); c2 = seg_check(xB, xP)
                if safe(c1, 1.10) and safe(c2, 1.10): plan = (ep, n, si, xg, Rg, ws, hs, Bt, xB, xP, tpre); break
            if plan: break
        if plan: break
    if plan: break
    print("  no transit; last c1", c1, "c2", c2)
if not plan:
    print("NO safe plan; not moving")
else:
    ep, n, si, xg, Rg, ws, hs, Bt, xB, xP, tpre = plan
    print("PLAN", ep, n, si, "B", None if Bt is None else np.round(Bt, 3))
    def rep(o, Gt, name, xc):
        qn = o["joint_pos"]; T = kin.fk(qn, H); R = T[:3, :3]; G = T[:3, 3] + R @ G_l; e = float(np.linalg.norm(G - Gt))
        print(name, "G", np.round(G, 4), "tgt", np.round(Gt, 4), "err", round(e, 4), "rot", round(rot_err(R, Rg), 2),
              "jerr", round(max(abs(qn[j] - float(xc[i])) for i, j in enumerate(arm)), 4)); return e
    obs = robot.move_joints(fopen, 0.8); okB = True
    if xB is not None:
        obs = robot.move_joints({j: float(xB[i]) for i, j in enumerate(arm)}, 3.0)
        okB = rep(obs, Bt, "at B", xB) < 0.03
    if okB:
        obs = robot.move_joints({j: float(xP[i]) for i, j in enumerate(arm)}, 2.5); rep(obs, tpre, "at P", xP)
    else: print("B error too large; stopped")
    print("DESCENT (height: arm joints), top to bottom:")
    for h, x in zip(hs[::-1], ws[::-1]): print(" ", h, [round(float(v), 5) for v in x])
    print("Rg", [round(float(v), 5) for v in Rg.ravel()], "G_l", [round(float(v), 5) for v in G_l], "s_c", s_c)
    for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]: print(l, np.round(obs["bodies"][l], 4))
    print("cube now", obs["perceived_objects"].get("orange_cube"), "tgt", np.round(tgt, 4))
```

Output:
```
samples 20 cube [-0.0613 -0.1498  1.0599]
ep True n x s 0 {'pe': 0.005, 'tilt': 5.515, 'yaw': 1.04, 'clr': 1.064, 'intr': 0.0, 'apz': -0.99, 'elx': -0.411, 'ely': -0.169, 'elz': 1.294}
ep True n x s 1 {'pe': 0.002, 'tilt': 5.721, 'yaw': 0.45, 'clr': 1.063, 'intr': 0.0, 'apz': -0.986, 'elx': -0.412, 'ely': -0.161, 'elz': 1.292}
ep True n y s 0 {'pe': 0.004, 'tilt': 4.542, 'yaw': 8.642, 'clr': 1.054, 'intr': 0.0, 'apz': -0.566, 'elx': -0.432, 'ely': -0.225, 'elz': 1.268}
ep True n y s 1 {'pe': 0.004, 'tilt': 4.562, 'yaw': 8.666, 'clr': 1.054, 'intr': 0.0, 'apz': -0.564, 'elx': -0.429, 'ely': -0.227, 'elz': 1.275}
ep False n x s 0 {'pe': 0.005, 'tilt': 5.514, 'yaw': 1.04, 'clr': 1.064, 'intr': 0.0, 'apz': -0.99, 'elx': -0.411, 'ely': -0.169, 'elz': 1.294}
ep False n x s 1 {'pe': 0.003, 'tilt': 6.228, 'yaw': 1.884, 'clr': 1.06, 'intr': 0.0, 'apz': -0.963, 'elx': -0.414, 'ely': -0.153, 'elz': 1.289}
ep False n y s 0 {'pe': 0.004, 'tilt': 4.542, 'yaw': 8.642, 'clr': 1.054, 'intr': 0.0, 'apz': -0.566, 'elx': -0.432, 'ely': -0.225, 'elz': 1.268}
ep False n y s 1 {'pe': 0.004, 'tilt': 4.562, 'yaw': 8.666, 'clr': 1.054, 'intr': 0.0, 'apz': -0.564, 'elx': -0.429, 'ely': -0.227, 'elz': 1.275}
cand True x 1 descent only to 0.06
cand True x 0 P height 0.12 descent safe True {'minz': 1.064, 'cube': 0.0, 'torso': 0.32, 'head': 0.32, 'maxy': -0.124} {'minz': 1.163, 'cube': 0.0, 'torso': 0.354, 'head': 0.339, 'maxy': -0.124}
  direct {'minz': 1.03, 'cube': 0.0, 'torso': 0.253, 'head': 0.336, 'maxy': -0.124}
  no transit; last c1 {'minz': 1.085, 'cube': 0.0, 'torso': 0.253, 'head': 0.336, 'maxy': -0.198} c2 {'minz': 1.183, 'cube': 0.0, 'torso': 0.356, 'head': 0.339, 'maxy': -0.124}
cand False x 1 descent only to 0.04
cand False x 0 P height 0.12 descent safe True {'minz': 1.064, 'cube': 0.0, 'torso': 0.32, 'head': 0.32, 'maxy': -0.124} {'minz': 1.163, 'cube': 0.0, 'torso': 0.354, 'head': 0.339, 'maxy': -0.124}
  direct {'minz': 1.03, 'cube': 0.0, 'torso': 0.253, 'head': 0.336, 'maxy': -0.124}
  no transit; last c1 {'minz': 1.085, 'cube': 0.0, 'torso': 0.253, 'head': 0.336, 'maxy': -0.198} c2 {'minz': 1.183, 'cube': 0.0, 'torso': 0.356, 'head': 0.339, 'maxy': -0.124}
NO safe plan; not moving
```

## Turn 6

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"]); arm = ARM_JOINTS["right"]; H = "right_hand_C_MC"
samp = []
for _ in range(15):
    po = robot.observe()["perceived_objects"].get("orange_cube")
    if po: samp.append(po["position"])
samp = np.array(samp); m5 = np.array([-0.0613, -0.1498, 1.0599])
newm = samp.mean(0) if len(samp) else m5
cube = (samp.sum(0) + 35 * m5) / (len(samp) + 35) if len(samp) else m5; cz = 1.06
print("new mean", np.round(newm, 4), "cube", np.round(cube, 4))
def fing(tc, tca, tm, tma, ti, im, ia, ip, idp):
    return {"right_thumb_CMC_FE": tc, "right_thumb_CMC_AA": tca, "right_thumb_MCP_FE": tm, "right_thumb_MCP_AA": tma,
            "right_thumb_IP": ti, "right_index_MCP_FE": im, "right_index_MCP_AA": ia, "right_index_PIP": ip, "right_index_DIP": idp,
            "right_middle_MCP_FE": 0.10, "right_middle_MCP_AA": 0.30, "right_middle_PIP": 1.55, "right_middle_DIP": 1.2}
def blend(a, b, s): return {j: a[j] + s * (b[j] - a[j]) for j in a}
closed = fing(1.87, 0.27, -0.49, 0.0, 0.03, 0.95, 0.29, 0.55, 0.03)
fopen = fing(0.90, 0.27, -0.49, 0.0, 0.03, 0.15, 0.29, 0.10, 0.03)
T0 = kin.fk(q0, H); R0, p0 = T0[:3, :3], T0[:3, 3]
FL = ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]
def local_pts(fc):
    qq = dict(q0); qq.update(fc); return {l: R0.T @ (kin.position(qq, l) - p0) for l in FL}
best = None
for s in np.linspace(0, 1, 81):
    L = local_pts(blend(fopen, closed, s)); d = np.linalg.norm(L["right_index_DP"] - L["right_thumb_DP"])
    if best is None or abs(d - 0.0777) < abs(best[1] - 0.0777): best = (s, d, L)
s_c, d_c, Lc = best
G_l = (Lc["right_thumb_DP"] + Lc["right_index_DP"]) / 2
ax_l = Lc["right_index_DP"] - Lc["right_thumb_DP"]; ax_l /= np.linalg.norm(ax_l)
app_l = G_l - (G_l @ ax_l) * ax_l; app_l /= np.linalg.norm(app_l)
Lo = local_pts(fopen); Lo["C_MC"] = np.zeros(3); Lo["wrist"] = R0.T @ (kin.position(q0, "right_wrist_yaw_link") - p0)
for l in FL:
    for f in (0.35, 0.7): Lo[f"{l}_{f}"] = Lo[l] * f
lims = np.array([kin.limits[j] for j in arm]); xcur = np.array([q0[j] for j in arm])
def qa(x):
    qq = dict(q0); qq.update({j: float(x[i]) for i, j in enumerate(arm)}); return qq
def geo(x):
    T = kin.fk(qa(x), H); R = T[:3, :3]; o = T[:3, 3]
    return R, o, o + R @ G_l, R @ ax_l, R @ app_l, {k: o + R @ v for k, v in Lo.items()}
def elb(x): return kin.position(qa(x), "right_elbow_link")
def GR(qd):
    T = kin.fk(qd, H); return T[:3, 3] + T[:3, :3] @ G_l, T[:3, :3]
def rot_err(R, Rt): return float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rt) - 1) / 2, -1, 1))))
tgt = np.array([cube[0], cube[1], cz + 0.015]); tpre = tgt + np.array([0, 0, 0.12])
def mkbox(m, mt): return (np.array([cube[0] - 0.025 - m, cube[1] - 0.025 - m, 1.03]), np.array([cube[0] + 0.025 + m, cube[1] + 0.025 + m, cz + 0.025 + mt]))
BOX = mkbox(0.01, 0.01); BIG = mkbox(0.025, 0.035); TOUCH = mkbox(0.003, 0.003)
def inreg(p): return -0.24 < p[0] < 0.32 and -0.46 < p[1] < 0.46
def pen(p, box): return max(0.0, min(np.min(p - box[0]), np.min(box[1] - p)))
def opt(f, xs, iters=50):
    x = xs.copy(); lam = 1e-2; r = f(x); c = r @ r
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for i in range(7):
            dx = np.zeros(7); dx[i] = 1e-5; J[:, i] = (f(x + dx) - r) / 1e-5
        step = -np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ r)
        xn = np.clip(x + step, lims[:, 0] + 0.02, lims[:, 1] - 0.02); rn = f(xn); cn = rn @ rn
        if cn < c: x, r, c = xn, rn, cn; lam = max(lam * 0.5, 1e-5)
        else: lam *= 5
        if lam > 1e4: break
    return x, c
def res(x):
    R, o, G, a, ap, P = geo(x)
    tz = [max(0.0, 1.055 - p[2]) if inreg(p) else 0.0 for p in P.values()]; dp = [pen(p, BOX) for p in P.values()]
    return np.concatenate([30 * (G - tgt), [1.5 * a[2], 1.5 * a[1], 0.7 * max(0.0, ap[2] + 0.2), 0.25 * (ap[2] + 1.0)],
                           60 * np.array(tz), 60 * np.array(dp), 0.01 * (x - xcur)])
def evaluate(x):
    R, o, G, a, ap, P = geo(x); ah = np.hypot(a[0], a[1]); qq = qa(x); qq.update(fopen)
    allp = dict(P); allp.update({"r_" + l: kin.position(qq, l) for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]})
    return dict(pe=float(np.linalg.norm(G - tgt)), tilt=float(np.degrees(np.arcsin(min(1.0, abs(a[2]))))),
                yaw=float(np.degrees(np.arcsin(min(1.0, abs(a[1]) / max(ah, 1e-6))))),
                clr=float(min([p[2] for p in allp.values() if inreg(p)], default=9.0)),
                intr=float(max(pen(p, BOX) for p in allp.values())), apz=float(ap[2]))
qik, _ = kin.ik_position(q0, H, tgt, arm, offset=PALM_POINT["right"]); xik = np.array([qik[j] for j in arm])
gs = []
for xs in (xik, xcur):
    x, c = opt(res, xs, 60); ev = evaluate(x); gs.append((x, ev)); print("grasp cand", {k: round(v, 4) for k, v in ev.items()})
gv = sorted([g for g in gs if g[1]["pe"] < 0.006 and g[1]["tilt"] < 10 and g[1]["yaw"] < 10 and g[1]["clr"] > 1.05
             and g[1]["intr"] < 0.002 and g[1]["apz"] < -0.8], key=lambda g: g[1]["pe"])
TA = np.array(obs["bodies"]["torso_link"]); HEAD = np.array(obs["bodies"]["head_pitch_link"])
TB = np.array([HEAD[0] - 0.02, 0.0, HEAD[2] - 0.07]); HT = HEAD + np.array([0.03, 0.0, 0.12])
def dsg(p, a, b):
    ab = b - a; t = np.clip((p - a) @ ab / (ab @ ab), 0, 1); return float(np.linalg.norm(p - a - t * ab))
def seg_check(xa, xb, nn=12, cbox=BIG):
    mz, ci, tor, hd, my = 9.0, 0.0, 9.0, 9.0, -9.0
    for t in np.linspace(0, 1, nn):
        xi = xa + t * (xb - xa); R, o, G, a, ap, P = geo(xi); el = elb(xi)
        hp_ = list(P.values()); armp = [el + s * (P["wrist"] - el) for s in (0.0, 0.33, 0.67)]
        for p in hp_ + armp:
            if inreg(p): mz = min(mz, p[2])
            tor = min(tor, dsg(p, TA, TB)); hd = min(hd, dsg(p, HEAD, HT)); my = max(my, p[1])
        for p in hp_: ci = max(ci, pen(p, cbox))
    return dict(minz=round(float(mz), 3), cube=round(float(ci), 4), torso=round(tor, 3), head=round(hd, 3), maxy=round(float(my), 3))
def safe(c, mz): return c["minz"] > mz and c["cube"] < 1e-6 and c["torso"] > 0.18 and c["head"] > 0.16 and c["maxy"] < 0.08
def downsample(path, mz, cbox, maxd):
    idx = [0]; i = 0
    while i < len(path) - 1:
        j = i + 1; c = seg_check(path[i], path[j], 8, cbox)
        if not safe(c, mz): return None, (i, c)
        while j + 1 < len(path) and np.max(np.abs(path[j + 1] - path[i])) < maxd and safe(seg_check(path[i], path[j + 1], 14, cbox), mz): j += 1
        idx.append(j); i = j
    return idx, None
def logR(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-6: return np.zeros(3)
    if th > np.pi - 1e-3:
        i = int(np.argmax(np.diag(R))); v = R[:, i] + np.eye(3)[i]; return v / np.linalg.norm(v) * th
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th)) * th
def expR(w):
    th = np.linalg.norm(w)
    if th < 1e-9: return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
def ik_pose(Gt, Rt, xs, wR, iters=40):
    def f(x):
        G, R = GR(qa(x)); return np.concatenate([30 * (G - Gt), wR * (R - Rt).ravel(), 0.03 * (x - xs)])
    x, _ = opt(f, xs, iters); G, R = GR(qa(x)); return x, float(np.linalg.norm(G - Gt)), rot_err(R, Rt)
if not gv:
    print("NO valid grasp pose; not moving")
else:
    xg = gv[0][0]; Rg = geo(xg)[0]
    Gc, Rc = GR(q0); wrel = logR(Rc.T @ Rg); ang = float(np.degrees(np.linalg.norm(wrel)))
    print("xg", [round(float(v), 4) for v in xg], "Gc", np.round(Gc, 4), "rotation to grasp deg", round(ang, 1))
    def build(zh, sA, wmid):
        kp = [(Gc, 0.0), (np.array([Gc[0], Gc[1], zh]), sA), (np.array([cube[0], cube[1], zh]), 1.0), (tpre, 1.0)]
        path = [xcur.copy()]; x = xcur.copy()
        for (Ga, sa), (Gb, sb) in zip(kp[:-1], kp[1:]):
            n = int(max(2, np.ceil(np.linalg.norm(Gb - Ga) / 0.012), np.ceil(ang * (sb - sa) / 4.0)))
            for k in range(1, n + 1):
                t = k / n; Gt = Ga + t * (Gb - Ga); s = sa + t * (sb - sa)
                Rt = Rc @ expR(s * wrel); wR = 1.0 if s > 0.999 else wmid + (1 - wmid) * s * s
                xn, pe, re = ik_pose(Gt, Rt, x, wR); jump = float(np.max(np.abs(xn - x)))
                if pe > 0.006 or jump > 0.4 or (s > 0.999 and re > 3.0) or re > (30 if wmid >= 0.5 else 70):
                    return None, dict(at=list(np.round(Gt, 3)), s=round(s, 2), pe=round(pe, 4), re=round(re, 1), jump=round(jump, 3))
                x = xn; path.append(x.copy())
        return path, None
    plan = None
    for (zh, sA, wmid) in [(1.25, 0.3, 0.5), (1.25, 0.0, 0.5), (1.25, 0.3, 0.1), (1.22, 0.3, 0.1), (1.30, 0.3, 0.1)]:
        path, why = build(zh, sA, wmid)
        if path is None: print("variant", zh, sA, wmid, "IK fail", why); continue
        idx, why = downsample(path, 1.075, BIG, 0.6)
        if idx is None: print("variant", zh, sA, wmid, "unsafe at", why[0], why[1]); continue
        plan = (zh, sA, wmid, path, idx); break
    if plan is None:
        print("NO safe transit; not moving")
    else:
        zh, sA, wmid, path, idx = plan
        print("PLAN zh", zh, "sA", sA, "wmid", wmid, "dense", len(path), "moves", len(idx) - 1)
        log("transit", zh=zh, idx=idx, xg=[float(v) for v in xg])
        obs = robot.move_joints(fopen, 0.8); xprev = xcur; ok = True
        for k in idx[1:]:
            xt = path[k]; d = float(np.max(np.abs(xt - xprev))); dur = max(1.2, d / 0.35)
            obs = robot.move_joints({j: float(xt[i]) for i, j in enumerate(arm)}, dur)
            Ga_, _ = GR(obs["joint_pos"]); Gp_, _ = GR(qa(xt)); e = float(np.linalg.norm(Ga_ - Gp_))
            print("wp", k, "dur", round(dur, 2), "G", np.round(Ga_, 4), "plan", np.round(Gp_, 4), "err", round(e, 4)); xprev = xt
            if e > 0.025: ok = False; print("tracking error too large; stopping"); break
        if ok:
            qn = obs["joint_pos"]; xa = np.array([qn[j] for j in arm]); Ga_, Ra_ = GR(qn)
            eP = float(np.linalg.norm(Ga_ - tpre)); rP = rot_err(Ra_, Rg)
            po = robot.observe()["perceived_objects"].get("orange_cube"); cnow = np.array(po["position"]) if po else cube
            print("at P err", round(eP, 4), "rot", round(rP, 2), "cube now", np.round(cnow, 4))
            if eP < 0.012 and rP < 5 and np.linalg.norm(cnow[:2] - cube[:2]) < 0.015:
                dpath = [xa]; x = xa; dok = True
                for h in (0.10, 0.08, 0.06, 0.04, 0.02, 0.0):
                    xn, pe, re = ik_pose(tgt + np.array([0, 0, h]), Rg, x, 1.0, 60)
                    if pe > 0.004 or re > 3 or np.max(np.abs(xn - x)) > 0.3: dok = False; print("descent IK fail", h, round(pe, 4), round(re, 2)); break
                    dpath.append(xn); x = xn
                if dok:
                    didx, why = downsample(dpath, 1.05, TOUCH, 0.5)
                    if didx is None: print("descent unsafe", why)
                    else:
                        xprev = xa
                        for k in didx[1:]:
                            xt = dpath[k]; dur = max(1.5, float(np.max(np.abs(xt - xprev))) / 0.25)
                            obs = robot.move_joints({j: float(xt[i]) for i, j in enumerate(arm)}, dur); xprev = xt
                            Ga_, Ra_ = GR(obs["joint_pos"]); print("descent wp", k, "G", np.round(Ga_, 4), "rot", round(rot_err(Ra_, Rg), 2))
                        Ga_, _ = GR(obs["joint_pos"]); print("AT GRASP err", round(float(np.linalg.norm(Ga_ - tgt)), 4), "G", np.round(Ga_, 4), "tgt", np.round(tgt, 4))
            else: print("not descending")
        qn = obs["joint_pos"]
        print("arm", {j: round(qn[j], 4) for j in arm})
        for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]: print(l, np.round(obs["bodies"][l], 4))
        print("cube now", obs["perceived_objects"].get("orange_cube"), "s_c", s_c, "G_l", np.round(G_l, 4))
```

Output:
```
new mean [-0.0622 -0.1524  1.0596] cube [-0.0616 -0.1506  1.0598]
grasp cand {'pe': 0.0025, 'tilt': 5.7211, 'yaw': 1.8883, 'clr': 1.0628, 'intr': 0.0, 'apz': -0.9626}
grasp cand {'pe': 0.0019, 'tilt': 5.1598, 'yaw': 0.1586, 'clr': 1.0666, 'intr': 0.0, 'apz': -0.9894}
xg [-1.6404, -0.1541, -1.5971, 1.3936, 2.598, -0.3055, 0.139] Gc [-0.3552 -0.2751  1.1773] rotation to grasp deg 146.5
variant 1.25 0.3 0.5 IK fail {'at': [np.float64(-0.192), np.float64(-0.206), np.float64(1.25)], 's': 0.69, 'pe': 0.0023, 're': 31.7, 'jump': 0.057}
variant 1.25 0.0 0.5 IK fail {'at': [np.float64(-0.141), np.float64(-0.184), np.float64(1.25)], 's': 0.73, 'pe': 0.0029, 're': 31.4, 'jump': 0.064}
variant 1.25 0.3 0.1 IK fail {'at': [np.float64(-0.062), np.float64(-0.151), np.float64(1.25)], 's': 1.0, 'pe': 0.0015, 're': 21.1, 'jump': 0.153}
variant 1.22 0.3 0.1 IK fail {'at': [np.float64(-0.062), np.float64(-0.151), np.float64(1.22)], 's': 1.0, 'pe': 0.0012, 're': 18.0, 'jump': 0.127}
variant 1.3 0.3 0.1 IK fail {'at': [np.float64(-0.355), np.float64(-0.275), np.float64(1.267)], 's': 0.22, 'pe': 0.0075, 're': 8.2, 'jump': 0.083}
NO safe transit; not moving
```

## Turn 7

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"]); arm = ARM_JOINTS["right"]; H = "right_hand_C_MC"
samp = []
for _ in range(10):
    po = robot.observe()["perceived_objects"].get("orange_cube")
    if po: samp.append(po["position"])
samp = np.array(samp); m6 = np.array([-0.0616, -0.1506, 1.0598])
cube = (samp.sum(0) + 50 * m6) / (len(samp) + 50) if len(samp) else m6; cz = 1.06
print("new mean", np.round(samp.mean(0), 4) if len(samp) else None, "cube", np.round(cube, 4))
def fing(tc, tca, tm, tma, ti, im, ia, ip, idp):
    return {"right_thumb_CMC_FE": tc, "right_thumb_CMC_AA": tca, "right_thumb_MCP_FE": tm, "right_thumb_MCP_AA": tma,
            "right_thumb_IP": ti, "right_index_MCP_FE": im, "right_index_MCP_AA": ia, "right_index_PIP": ip, "right_index_DIP": idp,
            "right_middle_MCP_FE": 0.10, "right_middle_MCP_AA": 0.30, "right_middle_PIP": 1.55, "right_middle_DIP": 1.2}
def blend(a, b, s): return {j: a[j] + s * (b[j] - a[j]) for j in a}
closed = fing(1.87, 0.27, -0.49, 0.0, 0.03, 0.95, 0.29, 0.55, 0.03)
fopen = fing(0.90, 0.27, -0.49, 0.0, 0.03, 0.15, 0.29, 0.10, 0.03)
T0 = kin.fk(q0, H); R0, p0 = T0[:3, :3], T0[:3, 3]
FL = ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]
def local_pts(fc):
    qq = dict(q0); qq.update(fc); return {l: R0.T @ (kin.position(qq, l) - p0) for l in FL}
best = None
for s in np.linspace(0, 1, 81):
    L = local_pts(blend(fopen, closed, s)); d = np.linalg.norm(L["right_index_DP"] - L["right_thumb_DP"])
    if best is None or abs(d - 0.0777) < abs(best[1] - 0.0777): best = (s, d, L)
s_c, d_c, Lc = best
G_l = (Lc["right_thumb_DP"] + Lc["right_index_DP"]) / 2
ax_l = Lc["right_index_DP"] - Lc["right_thumb_DP"]; ax_l /= np.linalg.norm(ax_l)
app_l = G_l - (G_l @ ax_l) * ax_l; app_l /= np.linalg.norm(app_l)
Lo = local_pts(fopen); Lo["C_MC"] = np.zeros(3); Lo["wrist"] = R0.T @ (kin.position(q0, "right_wrist_yaw_link") - p0)
for l in FL:
    for f in (0.35, 0.7): Lo[f"{l}_{f}"] = Lo[l] * f
lims = np.array([kin.limits[j] for j in arm]); xcur = np.array([q0[j] for j in arm])
def qa(x):
    qq = dict(q0); qq.update({j: float(x[i]) for i, j in enumerate(arm)}); return qq
def armd(x): return {j: float(x[i]) for i, j in enumerate(arm)}
def geo(x):
    T = kin.fk(qa(x), H); R = T[:3, :3]; o = T[:3, 3]
    return R, o, o + R @ G_l, R @ ax_l, R @ app_l, {k: o + R @ v for k, v in Lo.items()}
def elb(x): return kin.position(qa(x), "right_elbow_link")
def GR(qd):
    T = kin.fk(qd, H); return T[:3, 3] + T[:3, :3] @ G_l, T[:3, :3]
def rot_err(R, Rt): return float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rt) - 1) / 2, -1, 1))))
tgt = np.array([cube[0], cube[1], cz + 0.015])
def mkbox(m, mt): return (np.array([cube[0] - 0.025 - m, cube[1] - 0.025 - m, 1.03]), np.array([cube[0] + 0.025 + m, cube[1] + 0.025 + m, cz + 0.025 + mt]))
BOX = mkbox(0.01, 0.01); BIG = mkbox(0.025, 0.035); TOUCH = mkbox(0.003, 0.003)
def inreg(p): return -0.24 < p[0] < 0.32 and -0.46 < p[1] < 0.46
def pen(p, box): return max(0.0, min(np.min(p - box[0]), np.min(box[1] - p)))
def opt(f, xs, iters=50):
    x = xs.copy(); lam = 1e-2; r = f(x); c = r @ r
    for _ in range(iters):
        J = np.zeros((len(r), 7))
        for i in range(7):
            dx = np.zeros(7); dx[i] = 1e-5; J[:, i] = (f(x + dx) - r) / 1e-5
        step = -np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ r)
        xn = np.clip(x + step, lims[:, 0] + 0.02, lims[:, 1] - 0.02); rn = f(xn); cn = rn @ rn
        if cn < c: x, r, c = xn, rn, cn; lam = max(lam * 0.5, 1e-5)
        else: lam *= 5
        if lam > 1e4: break
    return x, c
def res(x, n):
    R, o, G, a, ap, P = geo(x); perp = a[1] if n == "x" else a[0]
    tz = [max(0.0, 1.055 - p[2]) if inreg(p) else 0.0 for p in P.values()]; dp = [pen(p, BOX) for p in P.values()]
    return np.concatenate([30 * (G - tgt), [1.5 * a[2], 1.5 * perp, 0.7 * max(0.0, ap[2] + 0.2), 0.25 * (ap[2] + 1.0)],
                           60 * np.array(tz), 60 * np.array(dp), 0.01 * (x - xcur)])
def evaluate(x, n):
    R, o, G, a, ap, P = geo(x); ah = np.hypot(a[0], a[1]); perp = a[1] if n == "x" else a[0]; qq = qa(x); qq.update(fopen)
    allp = dict(P); allp.update({"r_" + l: kin.position(qq, l) for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]})
    return dict(pe=float(np.linalg.norm(G - tgt)), tilt=float(np.degrees(np.arcsin(min(1.0, abs(a[2]))))),
                yaw=float(np.degrees(np.arcsin(min(1.0, abs(perp) / max(ah, 1e-6))))),
                clr=float(min([p[2] for p in allp.values() if inreg(p)], default=9.0)),
                intr=float(max(pen(p, BOX) for p in allp.values())), apz=float(ap[2]))
qik, _ = kin.ik_position(q0, H, tgt, arm, offset=PALM_POINT["right"]); xik = np.array([qik[j] for j in arm])
gs = []
for n in ("x", "y"):
    for xs in (xik, xcur):
        x, c = opt(lambda z, n=n: res(z, n), xs, 60); ev = evaluate(x, n); gs.append((n, x, ev))
        print("grasp cand", n, {k: round(v, 4) for k, v in ev.items()})
gv = [g for g in gs if g[2]["pe"] < 0.006 and g[2]["tilt"] < 10 and g[2]["yaw"] < 10 and g[2]["clr"] > 1.05
      and g[2]["intr"] < 0.002 and g[2]["apz"] < 0.1]
gv.sort(key=lambda g: (g[2]["apz"] > -0.8, g[2]["pe"] + 0.001 * (g[2]["tilt"] + g[2]["yaw"])))
TA = np.array(obs["bodies"]["torso_link"]); HEAD = np.array(obs["bodies"]["head_pitch_link"])
TB = np.array([HEAD[0] - 0.02, 0.0, HEAD[2] - 0.07]); HT = HEAD + np.array([0.03, 0.0, 0.12])
def dsg(p, a, b):
    ab = b - a; t = np.clip((p - a) @ ab / (ab @ ab), 0, 1); return float(np.linalg.norm(p - a - t * ab))
def seg_check(xa, xb, nn=12, cbox=BIG):
    mz, ci, tor, hd, my, gz = 9.0, 0.0, 9.0, 9.0, -9.0, 9.0
    for t in np.linspace(0, 1, nn):
        xi = xa + t * (xb - xa); R, o, G, a, ap, P = geo(xi); el = elb(xi)
        hp_ = list(P.values()); armp = [el + s * (P["wrist"] - el) for s in (0.0, 0.33, 0.67)]
        for p in hp_ + armp:
            if inreg(p): mz = min(mz, p[2])
            tor = min(tor, dsg(p, TA, TB)); hd = min(hd, dsg(p, HEAD, HT)); my = max(my, p[1]); gz = min(gz, p[2])
        for p in hp_: ci = max(ci, pen(p, cbox))
    return dict(minz=round(float(mz), 3), cube=round(float(ci), 4), torso=round(tor, 3), head=round(hd, 3), maxy=round(float(my), 3), gz=round(float(gz), 3))
def marg(c, mz):
    if c["cube"] > 1e-6: return -1.0
    return min(c["minz"] - mz, c["torso"] - 0.18, c["head"] - 0.16, 0.08 - c["maxy"], c["gz"] - 0.98)
def downsample(path, mz, cbox, maxd):
    idx = [0]; i = 0
    while i < len(path) - 1:
        j = i + 1; c = seg_check(path[i], path[j], 8, cbox)
        if marg(c, mz) <= 0: return None, (i, c)
        while j + 1 < len(path) and np.max(np.abs(path[j + 1] - path[i])) < maxd and marg(seg_check(path[i], path[j + 1], 14, cbox), mz) > 0: j += 1
        idx.append(j); i = j
    return idx, None
def ik_pose(Gt, Rt, xs, wR, iters=40):
    def f(x):
        G, R = GR(qa(x)); return np.concatenate([30 * (G - Gt), wR * (R - Rt).ravel(), 0.03 * (x - xs)])
    x, _ = opt(f, xs, iters); G, R = GR(qa(x)); return x, float(np.linalg.norm(G - Gt)), rot_err(R, Rt)
def Lj(u, v): return float(np.sum(np.abs(v - u)))
def plan_transit(xa, xb, mz):
    c = seg_check(xa, xb, 20)
    if marg(c, mz) > 0: return [xb], [c]
    mids = []
    for mask in range(1, 127):
        xm = xa.copy()
        for i in range(7):
            if (mask >> i) & 1: xm[i] = xb[i]
        mids.append(xm)
    rng = np.random.default_rng(7)
    lo = np.maximum(np.minimum(xa, xb) - 0.4, lims[:, 0] + 0.02); hi = np.minimum(np.maximum(xa, xb) + 0.4, lims[:, 1] - 0.02)
    for _ in range(80): mids.append(rng.uniform(lo, hi))
    m1 = [marg(seg_check(xa, xm, 8), mz) for xm in mids]; m2 = [marg(seg_check(xm, xb, 8), mz) for xm in mids]
    A = [i for i in range(len(mids)) if m1[i] > 0.005]; B = [i for i in range(len(mids)) if m2[i] > 0.005]
    two = sorted(set(A) & set(B), key=lambda i: Lj(xa, mids[i]) + Lj(mids[i], xb) - 5 * min(m1[i], m2[i]))
    print("direct", c, "safe first", len(A), "safe second", len(B), "two-seg", len(two))
    for i in two[:6]:
        ca = seg_check(xa, mids[i], 24); cb = seg_check(mids[i], xb, 24)
        if marg(ca, mz) > 0 and marg(cb, mz) > 0: return [mids[i], xb], [ca, cb]
    pairs = sorted([(i, k) for i in A for k in B if i != k], key=lambda p: Lj(xa, mids[p[0]]) + Lj(mids[p[0]], mids[p[1]]) + Lj(mids[p[1]], xb))
    for i, k in pairs[:80]:
        if marg(seg_check(mids[i], mids[k], 10), mz) > 0.005:
            ca = seg_check(xa, mids[i], 24); cm = seg_check(mids[i], mids[k], 24); cb = seg_check(mids[k], xb, 24)
            if min(marg(ca, mz), marg(cm, mz), marg(cb, mz)) > 0: return [mids[i], mids[k], xb], [ca, cm, cb]
    return None, None
plan = None
for (n, xg, ev) in gv[:3]:
    Rg = geo(xg)[0]; chain = [xg]; hs = [0.0]
    for h in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16):
        xn, pe, re = ik_pose(tgt + np.array([0, 0, h]), Rg, chain[-1], 1.0, 50)
        if pe > 0.005 or re > (3.0 if h <= 0.04 else 6.0) or np.max(np.abs(xn - chain[-1])) > 0.4:
            print("cand", n, "chain stop at", h, round(pe, 4), round(re, 2)); break
        chain.append(xn); hs.append(h)
    if hs[-1] < 0.10: print("cand", n, "chain only to", hs[-1]); continue
    down = chain[::-1]; hsd = hs[::-1]
    didx, why = downsample(down, 1.05, TOUCH, 0.5)
    if didx is None: print("cand", n, "descent unsafe", why); continue
    wps, cks = plan_transit(xcur, down[0], 1.08)
    if wps is None: print("cand", n, "no transit"); continue
    plan = (n, xg, Rg, hsd, down, wps, cks); break
if plan is None:
    print("NO plan; not moving")
else:
    n, xg, Rg, hsd, down, wps, cks = plan
    print("PLAN n", n, "top h", hsd[0], "transit segs", len(wps), cks)
    log("plan7", n=n, xg=[float(v) for v in xg], wps=[[float(v) for v in w] for w in wps])
    obs = robot.move_joints(fopen, 0.8); xprev = xcur; ok = True
    for xt in wps:
        d = float(np.max(np.abs(xt - xprev))); dur = max(1.5, d / 0.45)
        obs = robot.move_joints(armd(xt), dur)
        Ga, _ = GR(obs["joint_pos"]); Gp, _ = GR(qa(xt)); e = float(np.linalg.norm(Ga - Gp)); xprev = xt
        print("transit dur", round(dur, 2), "G", np.round(Ga, 4), "plan", np.round(Gp, 4), "err", round(e, 4))
        if e > 0.03: ok = False; print("tracking error; stop"); break
    if ok:
        qn = obs["joint_pos"]; xa = np.array([qn[j] for j in arm]); Ga, Ra = GR(qn)
        eT = float(np.linalg.norm(Ga - (tgt + np.array([0, 0, hsd[0]])))); rT = rot_err(Ra, Rg)
        cs = [robot.observe()["perceived_objects"].get("orange_cube") for _ in range(5)]
        cs = np.array([c["position"] for c in cs if c]); cnow = cs.mean(0) if len(cs) else cube
        mv = float(np.linalg.norm(cnow[:2] - cube[:2]))
        print("at top err", round(eT, 4), "rot", round(rT, 2), "cube now", np.round(cnow, 4), "moved", round(mv, 4))
        if eT < 0.015 and rT < 8 and mv < 0.015:
            i04 = hsd.index(0.04); stop = False
            for part, spd in (([xa] + down[1:i04 + 1], 0.3), (down[i04:], 0.15)):
                pidx, why = downsample(part, 1.05, TOUCH, 0.5)
                if pidx is None: print("descent part unsafe", why); break
                xprev = part[0]
                for k in pidx[1:]:
                    xt = part[k]; dur = max(1.5, float(np.max(np.abs(xt - xprev))) / spd)
                    obs = robot.move_joints(armd(xt), dur); xprev = xt
                    Ga, Ra = GR(obs["joint_pos"]); Gp, _ = GR(qa(xt)); e = float(np.linalg.norm(Ga - Gp))
                    print("descent wp", k, "dur", round(dur, 2), "G", np.round(Ga, 4), "err", round(e, 4), "rot", round(rot_err(Ra, Rg), 2))
                    if e > 0.012: stop = True; print("descent tracking error; stop"); break
                if stop: break
            Ga, Ra = GR(obs["joint_pos"])
            print("FINAL G", np.round(Ga, 4), "tgt", np.round(tgt, 4), "err", round(float(np.linalg.norm(Ga - tgt)), 4), "rot", round(rot_err(Ra, Rg), 2))
        else: print("not descending")
    qn = obs["joint_pos"]
    print("arm", {j: round(qn[j], 4) for j in arm})
    for l in FL + [H, "right_wrist_yaw_link", "right_elbow_link"]: print(l, np.round(obs["bodies"][l], 4))
    print("cube now", obs["perceived_objects"].get("orange_cube"), "s_c", s_c, "G_l", np.round(G_l, 4), "tgt", np.round(tgt, 4))
```

Output:
```
new mean [-0.0621 -0.1513  1.061 ] cube [-0.0617 -0.1507  1.06  ]
grasp cand x {'pe': 0.0025, 'tilt': 5.6873, 'yaw': 1.8781, 'clr': 1.0628, 'intr': 0.0, 'apz': -0.9624}
grasp cand x {'pe': 0.0019, 'tilt': 5.1201, 'yaw': 0.1571, 'clr': 1.0666, 'intr': 0.0, 'apz': -0.9894}
grasp cand y {'pe': 0.004, 'tilt': 5.6647, 'yaw': 22.1942, 'clr': 1.0535, 'intr': 0.0, 'apz': -0.1793}
grasp cand y {'pe': 0.0034, 'tilt': 4.2344, 'yaw': 8.1084, 'clr': 1.0566, 'intr': 0.0, 'apz': -0.5657}
cand x chain stop at 0.1 0.0021 7.78
cand x chain only to 0.08
direct {'minz': 1.071, 'cube': 0.0, 'torso': 0.253, 'head': 0.331, 'maxy': -0.12, 'gz': 1.071} safe first 94 safe second 97 two-seg 73
PLAN n x top h 0.16 transit segs 2 [{'minz': 1.127, 'cube': 0.0, 'torso': 0.253, 'head': 0.331, 'maxy': -0.129, 'gz': 1.113}, {'minz': 1.222, 'cube': 0.0, 'torso': 0.355, 'head': 0.331, 'maxy': -0.12, 'gz': 1.222}]
transit dur 6.22 G [-0.0114 -0.235   1.3782] plan [-0.0133 -0.2351  1.3899] err 0.0119
transit dur 2.35 G [-0.0627 -0.1506  1.2251] plan [-0.0617 -0.1507  1.235 ] err 0.01
at top err 0.01 rot 1.15 cube now [-0.0622 -0.1491  1.0624] moved 0.0017
descent wp 6 dur 1.5 G [-0.0645 -0.1502  1.1051] err 0.0104 rot 1.21
descent wp 2 dur 2.65 G [-0.0634 -0.1518  1.0776] err 0.0017 rot 0.24
FINAL G [-0.0634 -0.1518  1.0776] tgt [-0.0617 -0.1507  1.075 ] err 0.0032 rot 0.24
arm {'right_shoulder_pitch_joint': -1.6293, 'right_shoulder_roll_joint': -0.1235, 'right_shoulder_yaw_joint': -1.4715, 'right_elbow_joint': 1.4395, 'right_wrist_roll_joint': 2.5989, 'right_wrist_pitch_joint': -0.2172, 'right_wrist_yaw_joint': 0.1982}
right_thumb_DP [-0.1085 -0.1277  1.0646]
right_index_DP [-0.0048 -0.1276  1.0885]
right_middle_DP [-0.0298 -0.1515  1.1024]
right_ring_DP [-0.0261 -0.1647  1.1186]
right_pinky_DP [-0.024  -0.1779  1.1323]
right_hand_C_MC [-0.1371 -0.1209  1.1959]
right_wrist_yaw_link [-0.1856 -0.1211  1.2282]
right_elbow_link [-0.412  -0.1586  1.2943]
cube now {'position': [-0.0674, -0.1482, 1.0586], 'size_m': 0.05, 'source': 'vision estimate (noisy)'} s_c 0.42500000000000004 G_l [0.0593 0.0276 0.127 ] tgt [-0.0617 -0.1507  1.075 ]
```

# Latest observation

```json
{"sim_time": 45.825, "perceived_objects": {"orange_cube": {"position": [-0.0644, -0.1493, 1.0631], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4921, 0.2311, 1.1084], "right_hand_C_MC": [-0.1371, -0.1209, 1.1959], "left_thumb_DP": [-0.3702, 0.2503, 1.1008], "left_index_DP": [-0.3593, 0.2538, 1.0657], "left_middle_DP": [-0.3667, 0.2421, 1.048], "left_ring_DP": [-0.3733, 0.2276, 1.0301], "left_pinky_DP": [-0.3761, 0.2088, 1.0344], "right_thumb_DP": [-0.1085, -0.1277, 1.0646], "right_index_DP": [-0.0048, -0.1276, 1.0885], "right_middle_DP": [-0.0298, -0.1515, 1.1024], "right_ring_DP": [-0.0261, -0.1647, 1.1186], "right_pinky_DP": [-0.024, -0.1779, 1.1323], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6502, -0.0176, 1.4471], "left_elbow_link": [-0.7659, 0.1784, 1.15], "right_elbow_link": [-0.412, -0.1586, 1.2943], "left_wrist_yaw_link": [-0.5305, 0.2207, 1.1502], "right_wrist_yaw_link": [-0.1856, -0.1211, 1.2282]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.928, 0.0205, -0.3567, 0.1057], "right_hand_C_MC": [0.4007, -0.786, 0.2108, -0.4209]}, "joint_pos": {"waist_yaw_joint": 0.0002, "waist_roll_joint": -0.0032, "waist_pitch_joint": 0.3633, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0332, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0981, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -1.6293, "right_shoulder_roll_joint": -0.1235, "right_shoulder_yaw_joint": -1.4715, "right_elbow_joint": 1.4395, "right_wrist_roll_joint": 2.5989, "right_wrist_pitch_joint": -0.2172, "right_wrist_yaw_joint": 0.1982, "right_index_MCP_FE": 0.151, "right_index_MCP_AA": 0.2878, "right_index_PIP": 0.1002, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.1007, "right_middle_MCP_AA": 0.2981, "right_middle_PIP": 1.5498, "right_middle_DIP": 1.2, "right_pinky_CMC": 0.1002, "right_pinky_MCP_FE": 0.1008, "right_pinky_MCP_AA": 0.2982, "right_pinky_PIP": 1.5498, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.1007, "right_ring_MCP_AA": 0.2981, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 0.9161, "right_thumb_CMC_AA": 0.2801, "right_thumb_MCP_FE": -0.5237, "right_thumb_MCP_AA": 0.0069, "right_thumb_IP": -0.0}}
```
