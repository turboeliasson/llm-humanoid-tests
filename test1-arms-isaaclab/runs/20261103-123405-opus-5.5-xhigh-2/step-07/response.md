Planning failed last turn because the 146° reorientation was forced along a Cartesian path. This turn I plan the transit in joint space instead: try the direct move, then one or two intermediate joint waypoints (staged joint subsets and random samples), and check each segment for clearance from the table, cube, torso and head. If a safe plan exists, the code moves above the cube, checks the cube is still in place, and descends with a fixed orientation in two stages to the open-hand grasp pose.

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