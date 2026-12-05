# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 3 of at most 20.

# Your earlier turns

## Turn 1

```python
obs = robot.observe()
q = dict(obs["joint_pos"])
side = "right"
arm = ARM_JOINTS[side]
print("arm joints:", arm)
print("PALM_POINT:", PALM_POINT[side])
hp = hand_point(obs, side)
print("pinch pt now:", np.round(hp, 4))
T = kin.fk(q, "right_hand_C_MC")
print("hand R now:\n", np.round(T[:3, :3], 3))
for j in arm:
    print(j, round(q[j], 3), np.round(kin.limits[j], 3))
for f in ["thumb", "index"]:
    for j in HAND_JOINTS[side][f]:
        print(j, round(q[j], 3), np.round(kin.limits[j], 3))
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("cube:", cube)

tips = [f"right_{f}_DP" for f in ["thumb", "index", "middle", "ring", "pinky"]] + ["right_hand_C_MC"]

def min_z_over_table(qq):
    w = 9.0
    for l in tips:
        p = kin.position(qq, l)
        if -0.25 < p[0] < 0.32 and -0.46 < p[1] < 0.46:
            w = min(w, p[2])
    return w

def path_min_z(q0, tgt, n=12):
    w = 9.0
    for a in np.linspace(0, 1, n):
        qq = dict(q0)
        for j in tgt:
            qq[j] = q0[j] + a * (tgt[j] - q0[j])
        w = min(w, min_z_over_table(qq))
    return w

def solve(q0, target):
    sol, err = kin.ik_position(q0, "right_hand_C_MC", np.array(target), arm, offset=PALM_POINT[side])
    return {j: float(sol[j]) for j in arm}, err

# Step 1: lift straight up 12 cm
t1 = hp + np.array([0, 0, 0.12])
tg1, e1 = solve(q, t1)
pm1 = path_min_z(q, tg1)
print("lift IK err", round(e1, 4), "path min z over table", round(pm1, 3))
ok = False
if e1 < 0.01 and pm1 > 1.06:
    obs = robot.move_joints(tg1, 1.5)
    hp1 = hand_point(obs, side)
    print("after lift pinch pt:", np.round(hp1, 4), "target", np.round(t1, 4))
    ok = True
else:
    print("lift skipped")

# Step 2: move above cube, pinch point ~13 cm above cube center
if ok:
    q = dict(obs["joint_pos"])
    t2 = np.array([cube[0], cube[1], cube[2] + 0.14])
    tg2, e2 = solve(q, t2)
    pm2 = path_min_z(q, tg2)
    print("pregrasp IK err", round(e2, 4), "path min z over table", round(pm2, 3))
    if e2 < 0.015 and pm2 > 1.12:
        obs = robot.move_joints(tg2, 2.0)
        hp2 = hand_point(obs, side)
        print("after pregrasp pinch pt:", np.round(hp2, 4), "target", np.round(t2, 4))
    else:
        print("pregrasp skipped")

q = obs["joint_pos"]
print("hand R:\n", np.round(kin.fk(q, "right_hand_C_MC")[:3, :3], 3))
for l in tips:
    print(l, np.round(obs["bodies"][l], 4))
print("arm q:", {j: round(q[j], 3) for j in arm})
print("cube now:", obs["perceived_objects"].get("orange_cube"))
```

Output:
```
arm joints: ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
PALM_POINT: (0.08611175437468235, 0.006718550527126339, 0.1156889716558436)
pinch pt now: [-0.351  -0.2473  1.0829]
hand R now:
 [[ 0.742  0.021  0.67 ]
 [ 0.173 -0.972 -0.161]
 [ 0.647  0.236 -0.725]]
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
cube: [-0.0654 -0.1525  1.0549]
lift IK err 0.0011 path min z over table 9.0
after lift pinch pt: [-0.3509 -0.247   1.1992] target [-0.351  -0.2473  1.2029]
pregrasp IK err 0.0032 path min z over table 1.1
pregrasp skipped
hand R:
 [[ 0.494 -0.044  0.868]
 [ 0.222 -0.959 -0.175]
 [ 0.841  0.28  -0.464]]
right_thumb_DP [-0.3752 -0.2488  1.2128]
right_index_DP [-0.3528 -0.2547  1.1809]
right_middle_DP [-0.355  -0.2457  1.158 ]
right_ring_DP [-0.3567 -0.2315  1.1405]
right_pinky_DP [-0.3595 -0.2124  1.1409]
right_hand_C_MC [-0.4936 -0.2394  1.1786]
arm q: {'right_shoulder_pitch_joint': 0.132, 'right_shoulder_roll_joint': -0.238, 'right_shoulder_yaw_joint': -0.083, 'right_elbow_joint': -0.709, 'right_wrist_roll_joint': 1.54, 'right_wrist_pitch_joint': -0.045, 'right_wrist_yaw_joint': -0.74}
cube now: {'position': [-0.0665, -0.1495, 1.0564], 'size_m': 0.05, 'source': 'vision estimate (noisy)'}
```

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

# Latest observation

```json
{"sim_time": 32.3, "perceived_objects": {"orange_cube": {"position": [-0.06, -0.1535, 1.0622], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4919, 0.2309, 1.1087], "right_hand_C_MC": [-0.4936, -0.2394, 1.1786], "left_thumb_DP": [-0.3701, 0.2501, 1.1009], "left_index_DP": [-0.3592, 0.2536, 1.0658], "left_middle_DP": [-0.3667, 0.2421, 1.0481], "left_ring_DP": [-0.3733, 0.2276, 1.0301], "left_pinky_DP": [-0.3761, 0.2088, 1.0344], "right_thumb_DP": [-0.3752, -0.2488, 1.2128], "right_index_DP": [-0.3528, -0.2547, 1.1809], "right_middle_DP": [-0.355, -0.2457, 1.158], "right_ring_DP": [-0.3567, -0.2315, 1.1405], "right_pinky_DP": [-0.3595, -0.2124, 1.1409], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6496, -0.019, 1.4468], "left_elbow_link": [-0.7657, 0.1781, 1.1506], "right_elbow_link": [-0.7796, -0.2592, 1.1729], "left_wrist_yaw_link": [-0.5303, 0.2203, 1.1505], "right_wrist_yaw_link": [-0.5442, -0.2294, 1.2056]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9281, 0.0213, -0.3559, 0.1071], "right_hand_C_MC": [0.8539, 0.0521, 0.5004, 0.1333]}, "joint_pos": {"waist_yaw_joint": -0.0, "waist_roll_joint": 0.0002, "waist_pitch_joint": 0.365, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0332, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": 0.1318, "right_shoulder_roll_joint": -0.2383, "right_shoulder_yaw_joint": -0.0833, "right_elbow_joint": -0.7087, "right_wrist_roll_joint": 1.5401, "right_wrist_pitch_joint": -0.045, "right_wrist_yaw_joint": -0.7398, "right_index_MCP_FE": 0.948, "right_index_MCP_AA": 0.2918, "right_index_PIP": 0.5467, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4462, "right_middle_MCP_AA": 0.3059, "right_middle_PIP": 1.3854, "right_middle_DIP": 1.3497, "right_pinky_CMC": 0.0988, "right_pinky_MCP_FE": 0.0979, "right_pinky_MCP_AA": 0.3002, "right_pinky_PIP": 1.5499, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.098, "right_ring_MCP_AA": 0.3003, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.8211, "right_thumb_CMC_AA": 0.1429, "right_thumb_MCP_FE": -0.4928, "right_thumb_MCP_AA": 0.0744, "right_thumb_IP": 0.03}}
```
