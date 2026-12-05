# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 2 of at most 20.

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

# Latest observation

```json
{"sim_time": 32.3, "perceived_objects": {"orange_cube": {"position": [-0.0568, -0.1501, 1.0622], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4919, 0.2309, 1.1087], "right_hand_C_MC": [-0.4936, -0.2394, 1.1786], "left_thumb_DP": [-0.3701, 0.2501, 1.1009], "left_index_DP": [-0.3592, 0.2536, 1.0658], "left_middle_DP": [-0.3667, 0.2421, 1.0481], "left_ring_DP": [-0.3733, 0.2276, 1.0301], "left_pinky_DP": [-0.3761, 0.2088, 1.0344], "right_thumb_DP": [-0.3752, -0.2488, 1.2128], "right_index_DP": [-0.3528, -0.2547, 1.1809], "right_middle_DP": [-0.355, -0.2457, 1.158], "right_ring_DP": [-0.3567, -0.2315, 1.1405], "right_pinky_DP": [-0.3595, -0.2124, 1.1409], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6496, -0.019, 1.4468], "left_elbow_link": [-0.7657, 0.1781, 1.1506], "right_elbow_link": [-0.7796, -0.2592, 1.1729], "left_wrist_yaw_link": [-0.5303, 0.2203, 1.1505], "right_wrist_yaw_link": [-0.5442, -0.2294, 1.2056]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9281, 0.0213, -0.3559, 0.1071], "right_hand_C_MC": [0.8539, 0.0521, 0.5004, 0.1333]}, "joint_pos": {"waist_yaw_joint": -0.0, "waist_roll_joint": 0.0002, "waist_pitch_joint": 0.365, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0332, "left_shoulder_roll_joint": -0.1297, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": 0.1318, "right_shoulder_roll_joint": -0.2383, "right_shoulder_yaw_joint": -0.0833, "right_elbow_joint": -0.7087, "right_wrist_roll_joint": 1.5401, "right_wrist_pitch_joint": -0.045, "right_wrist_yaw_joint": -0.7398, "right_index_MCP_FE": 0.948, "right_index_MCP_AA": 0.2918, "right_index_PIP": 0.5467, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.4462, "right_middle_MCP_AA": 0.3059, "right_middle_PIP": 1.3854, "right_middle_DIP": 1.3497, "right_pinky_CMC": 0.0988, "right_pinky_MCP_FE": 0.0979, "right_pinky_MCP_AA": 0.3002, "right_pinky_PIP": 1.5499, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.098, "right_ring_MCP_AA": 0.3003, "right_ring_PIP": 1.5498, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.8211, "right_thumb_CMC_AA": 0.1429, "right_thumb_MCP_FE": -0.4928, "right_thumb_MCP_AA": 0.0744, "right_thumb_IP": 0.03}}
```
