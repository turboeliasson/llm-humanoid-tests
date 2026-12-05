# Task

Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, and hold it there for 2 seconds. Then print TASK_COMPLETE.

This is turn 8 of at most 20.

(Turns 1-1 are omitted; their effects are in the observation.)

# Your earlier turns

## Turn 2

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
side = "right"
base = "right_hand_C_MC"
thumb_link = "right_thumb_DP"
index_link = "right_index_DP"

thumb0 = kin.position(q0, thumb_link)
index0 = kin.position(q0, index_link)
center0 = (thumb0 + index0) / 2.0
gap0 = float(np.linalg.norm(thumb0 - index0))
axis = (thumb0 - index0) / max(gap0, 1e-9)
desired_gap = 0.075

targets = {}
errors = {}
for finger, link, sign in (
    ("thumb", thumb_link, 1.0),
    ("index", index_link, -1.0),
):
    fingertip_target = center0 + sign * desired_gap * axis / 2.0
    solution, error = kin.ik_position(
        q0, link, fingertip_target, HAND_JOINTS[side][finger]
    )
    targets.update({
        name: float(np.clip(value, *kin.limits[name]))
        for name, value in solution.items()
    })
    errors[finger] = float(error)

q_candidate = dict(q0)
q_candidate.update(targets)
predicted_gap = float(np.linalg.norm(
    kin.position(q_candidate, thumb_link)
    - kin.position(q_candidate, index_link)
))
largest_change = max(
    (abs(value - q0[name]) for name, value in targets.items()),
    default=0.0
)

clearance_ok = True
for fraction in np.linspace(0.0, 1.0, 15):
    q_check = dict(q0)
    q_check.update({
        name: q0[name] + fraction * (value - q0[name])
        for name, value in targets.items()
    })
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        x, y, z = kin.position(q_check, f"right_{finger}_DP")
        if -0.24 <= x <= 0.32 and abs(y) <= 0.46 and z < 1.075:
            clearance_ok = False

if (
    max(errors.values()) <= 0.006
    and 0.067 <= predicted_gap <= 0.085
    and largest_change <= 0.8
    and clearance_ok
):
    obs = robot.move_joints(targets, duration=1.5)
    phase = "pinch_opened"
else:
    phase = "opening_geometry_check_failed"

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
rotation = pose[:3, :3]
origin = pose[:3, 3]
tips = {
    finger: kin.position(q_actual, f"right_{finger}_DP")
    for finger in ("thumb", "index", "middle", "ring", "pinky")
}
actual_gap = float(np.linalg.norm(tips["thumb"] - tips["index"]))
actual_center = (tips["thumb"] + tips["index"]) / 2.0

print(json.dumps({
    "phase": phase,
    "sim_time": obs["sim_time"],
    "gap_before_m": gap0,
    "gap_predicted_m": predicted_gap,
    "gap_actual_m": actual_gap,
    "finger_ik_errors_m": errors,
    "largest_requested_joint_change_rad": largest_change,
    "clearance_ok": clearance_ok,
    "maximum_joint_tracking_error_rad": (
        max(abs(q_actual[name] - value) for name, value in targets.items())
        if phase == "pinch_opened" else None
    ),
    "fingertip_midpoint_world": actual_center.tolist(),
    "hand_point_world": np.asarray(hand_point(obs, side)).tolist(),
    "hand_base_world": origin.tolist(),
    "hand_rotation": rotation.tolist(),
    "tips_world": {name: value.tolist() for name, value in tips.items()},
    "tips_local": {
        name: (rotation.T @ (value - origin)).tolist()
        for name, value in tips.items()
    },
    "pinch_joints_actual": {
        name: q_actual[name]
        for finger in ("thumb", "index")
        for name in HAND_JOINTS[side][finger]
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "pinch_opened", "sim_time": 60.9, "gap_before_m": 0.03943195889804221, "gap_predicted_m": 0.07327796041291282, "gap_actual_m": 0.07279454745153613, "finger_ik_errors_m": {"thumb": 0.001976280654546467, "index": 0.0010646856869982063}, "largest_requested_joint_change_rad": 0.2446999639034271, "clearance_ok": true, "maximum_joint_tracking_error_rad": 0.005994894852031224, "fingertip_midpoint_world": [-0.3630471408103098, -0.2515874983883067, 1.2159843684961986], "hand_point_world": [-0.3507313703331683, -0.24704396737730155, 1.2192956313951335], "hand_base_world": [-0.49189861176559846, -0.2403321434111525, 1.1897816656300446], "hand_rotation": [[0.4399831933162076, -0.05823130167234891, 0.8961160706964066], [0.23515556828380793, -0.9556024570545443, -0.1775555510302487], [0.866669950969855, 0.2888480834959979, -0.40675566518444267]], "tips_world": {"thumb": [-0.3846475066442406, -0.24535274715806168, 1.2446080231825905], "index": [-0.34144677497637904, -0.2578222496185517, 1.1873607138098068], "middle": [-0.3523474987092339, -0.24626448844568088, 1.1778387242507535], "ring": [-0.35297962075612643, -0.23223668019881943, 1.1600889217760912], "pinky": [-0.3558854256765787, -0.21321604824610588, 1.160128783254654]}, "tips_local": {"thumb": [0.09352441740267571, 0.014388818123548267, 0.0746999434280596], "index": [0.05998521753091863, 0.007253294877191744, 0.13891251012586506], "middle": [0.0496545319658942, -0.005906975200719863, 0.13096517494987903], "ring": [0.03729190566876365, -0.024402170366143044, 0.13512783771447268], "pinky": [0.04052075460233825, -0.04239761028027425, 0.12913046655741103]}, "pinch_joints_actual": {"right_thumb_CMC_FE": 1.8753, "right_thumb_CMC_AA": -0.0624, "right_thumb_MCP_FE": -0.4929, "right_thumb_MCP_AA": 0.3191, "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.7498, "right_index_MCP_AA": 0.3111, "right_index_PIP": 0.4554, "right_index_DIP": 0.03}, "objects": {"orange_cube": {"position": [-0.0619, -0.1548, 1.0611], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 3

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
fingers = ("thumb", "index", "middle", "ring", "pinky")
cube = np.asarray(
    obs["perceived_objects"]["orange_cube"]["position"], dtype=float
)

pose0 = kin.fk(q0, base)
tips0 = {
    finger: kin.position(q0, f"right_{finger}_DP")
    for finger in fingers
}
center0 = (tips0["thumb"] + tips0["index"]) / 2.0
center_offset = pose0[:3, :3].T @ (center0 - pose0[:3, 3])

horizontal_step = cube[:2] - center0[:2]
horizontal_step *= min(
    1.0, 0.18 / max(float(np.linalg.norm(horizontal_step)), 1e-9)
)
target = center0.copy()
target[:2] += horizontal_step
target[2] = max(1.24, float(center0[2]))

solution, error = kin.ik_position(
    q0, base, target, ARM_JOINTS["right"],
    offset=tuple(center_offset)
)
targets = {
    name: float(np.clip(value, *kin.limits[name]))
    for name, value in solution.items()
}
q_candidate = dict(q0)
q_candidate.update(targets)
predicted_center = kin.position(q_candidate, base, tuple(center_offset))
predicted_error = float(np.linalg.norm(predicted_center - target))
largest_change = max(
    abs(value - q0[name]) for name, value in targets.items()
)

check_links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_height_over_table = None
for fraction in np.linspace(0.0, 1.0, 31):
    q_check = dict(q0)
    q_check.update({
        name: q0[name] + float(fraction) * (value - q0[name])
        for name, value in targets.items()
    })
    for link in check_links:
        x, y, z = kin.position(q_check, link)
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            height = float(z - 1.035)
            minimum_height_over_table = (
                height if minimum_height_over_table is None
                else min(minimum_height_over_table, height)
            )
            if height < 0.055:
                clearance_ok = False

if (
    np.isfinite(predicted_error)
    and predicted_error <= 0.008
    and largest_change <= 1.2
    and clearance_ok
):
    obs = robot.move_joints(targets, duration=3.0)
    phase = "advanced_at_clearance"
else:
    phase = "staging_geometry_check_failed"

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
tips = {
    finger: kin.position(q_actual, f"right_{finger}_DP")
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))

print(json.dumps({
    "phase": phase,
    "sim_time": obs["sim_time"],
    "midpoint_start": center0.tolist(),
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(center - target)),
    "predicted_position_error_m": predicted_error,
    "largest_requested_joint_change_rad": largest_change,
    "clearance_ok": clearance_ok,
    "minimum_predicted_link_height_above_table_m": minimum_height_over_table,
    "maximum_arm_tracking_error_rad": (
        max(abs(q_actual[name] - value) for name, value in targets.items())
        if phase == "advanced_at_clearance" else None
    ),
    "gap_m": gap,
    "pinch_axis_world": (gap_vector / max(gap, 1e-9)).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "midpoint_local": (
        pose[:3, :3].T @ (center - pose[:3, 3])
    ).tolist(),
    "tips_world": {name: point.tolist() for name, point in tips.items()},
    "tips_local": {
        name: (pose[:3, :3].T @ (point - pose[:3, 3])).tolist()
        for name, point in tips.items()
    },
    "right_arm_joints": {
        name: q_actual[name] for name in ARM_JOINTS["right"]
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "advanced_at_clearance", "sim_time": 63.9, "midpoint_start": [-0.3630471408103098, -0.2515874983883067, 1.2159843684961986], "midpoint_target": [-0.19235842713111076, -0.19444414337181845, 1.24], "midpoint_actual": [-0.19392329041384854, -0.19461262535906773, 1.233506195843113], "correction_needed_xyz": [0.0015648632827377773, 0.00016848198724928043, 0.00649380415688694], "actual_position_error_m": 0.0066818167964776175, "predicted_position_error_m": 0.0019372733190899988, "largest_requested_joint_change_rad": 0.6756887682887772, "clearance_ok": true, "minimum_predicted_link_height_above_table_m": 0.1251738954552739, "maximum_arm_tracking_error_rad": 0.004368610126659567, "gap_m": 0.07281948692228307, "pinch_axis_world": [-0.6353198019067636, 0.10464453658845389, 0.7651263100085752], "hand_base_world": [-0.32193273287785495, -0.2085197240566942, 1.204637886914835], "hand_rotation": [[0.36709000974214584, 0.10788015172103034, 0.9239084799720613], [0.3596930999867422, -0.9324497723370432, -0.034036762970554496], [0.8578262961634829, 0.3448179964287887, -0.3810968069243954]], "midpoint_local": [0.07675726944801751, 0.01079631950520705, 0.10679403643313823], "tips_world": {"thumb": [-0.21705512141705705, -0.19080254462727209, 1.2613642485058951], "index": [-0.17079145941064, -0.19842270609086338, 1.205648143180331], "middle": [-0.18334800528955128, -0.18960319816846288, 1.1952884869482174], "ring": [-0.18603361289005255, -0.17694572970671216, 1.1767206185676027], "pinky": [-0.19232955114633632, -0.1587995932777065, 1.1755678605774504]}, "tips_local": {"thumb": [0.09353363526335695, 0.014354103059635274, 0.07467604388030855], "index": [0.05998090363267808, 0.007238535950778829, 0.1389120289859679], "middle": [0.04965705169350579, -0.0059120101837456945, 0.13095877417950477], "ring": [0.037295990281671944, -0.024406722697630726, 0.13512285464092907], "pinky": [0.04052298819370302, -0.04240378195449967, 0.1291276605413062]}, "right_arm_joints": {"right_shoulder_pitch_joint": -0.546, "right_shoulder_roll_joint": -0.3626, "right_shoulder_yaw_joint": -0.0089, "right_elbow_joint": -0.2282, "right_wrist_roll_joint": 1.5766, "right_wrist_pitch_joint": 0.041, "right_wrist_yaw_joint": -0.8046}, "objects": {"orange_cube": {"position": [-0.0653, -0.1533, 1.0654], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 4

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

pose0 = kin.fk(q0, base)
R0 = pose0[:3, :3]
thumb0 = kin.position(q0, "right_thumb_DP")
index0 = kin.position(q0, "right_index_DP")
center0 = (thumb0 + index0) / 2.0
offset = R0.T @ (center0 - pose0[:3, 3])

# Choose a horizontal pinch with the palm and unused fingers above it.
axis_local = R0.T @ (thumb0 - index0)
axis_local /= np.linalg.norm(axis_local)
up_local = -offset + np.dot(offset, axis_local) * axis_local
up_local /= np.linalg.norm(up_local)
axis_world = np.array([-1.0, 0.0, 0.0])
up_world = np.array([0.0, 0.0, 1.0])

local_basis = np.column_stack((
    axis_local, np.cross(up_local, axis_local), up_local
))
world_basis = np.column_stack((
    axis_world, np.cross(up_world, axis_world), up_world
))
R_goal = world_basis @ local_basis.T

def rotation_error(A, B):
    return float(np.arccos(np.clip(
        (np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0
    )))

# Take only a small part of the required rotation this turn.
relative = R_goal @ R0.T
angle = rotation_error(np.eye(3), relative)
if angle < 1e-8:
    R_target = R0.copy()
else:
    eigenvalues, eigenvectors = np.linalg.eig(relative)
    axis = np.real(eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))])
    axis /= np.linalg.norm(axis)
    skew_vector = np.array([
        relative[2, 1] - relative[1, 2],
        relative[0, 2] - relative[2, 0],
        relative[1, 0] - relative[0, 1]
    ])
    if np.dot(axis, skew_vector) < 0.0:
        axis = -axis
    step_angle = min(angle, 0.50)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0]
    ])
    incremental = (
        np.eye(3) + np.sin(step_angle) * K
        + (1.0 - np.cos(step_angle)) * (K @ K)
    )
    R_target = incremental @ R0

target = center0.copy()
target[2] = max(float(center0[2]), 1.245)

# Numerical pose IK uses only manufacturer geometry.
def residual(q):
    pose = kin.fk(q, base)
    R = pose[:3, :3]
    p = kin.position(q, base, tuple(offset))
    orientation = 0.5 * sum(
        (np.cross(R[:, k], R_target[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((target - p, 0.12 * orientation))

q_candidate = dict(q0)
for iteration in range(100):
    error = residual(q_candidate)
    if np.linalg.norm(error) < 0.0005:
        break
    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(q_candidate)
        lo, hi = kin.limits[name]
        delta = 1e-4 if probe[name] + 1e-4 <= hi else -1e-4
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    dq = -J.T @ np.linalg.solve(
        J @ J.T + (0.003 ** 2) * np.eye(6), error
    )
    dq *= min(1.0, 0.12 / max(float(np.max(np.abs(dq))), 1e-9))

    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1):
        trial = dict(q_candidate)
        for name, change in zip(joints, dq):
            trial[name] = float(np.clip(
                trial[name] + scale * change, *kin.limits[name]
            ))
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error):
            q_candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {name: q_candidate[name] for name in joints}
predicted_position_error = float(np.linalg.norm(
    kin.position(q_candidate, base, tuple(offset)) - target
))
predicted_rotation_error = rotation_error(
    kin.fk(q_candidate, base)[:3, :3], R_target
)
largest_change = max(abs(targets[name] - q0[name]) for name in joints)

links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")
for fraction in np.linspace(0.0, 1.0, 31):
    q_check = dict(q0)
    q_check.update({
        name: q0[name] + float(fraction) * (value - q0[name])
        for name, value in targets.items()
    })
    for link in links:
        x, y, z = kin.position(q_check, link)
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.055:
                clearance_ok = False

if (
    predicted_position_error <= 0.008
    and predicted_rotation_error <= 0.06
    and largest_change <= 0.75
    and clearance_ok
):
    obs = robot.move_joints(targets, duration=2.5)
    phase = "partial_pinch_reorientation"
else:
    phase = "no_motion_geometry_check"

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
tips = {
    finger: kin.position(q_actual, f"right_{finger}_DP")
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))

print(json.dumps({
    "phase": phase,
    "sim_time": obs["sim_time"],
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": predicted_position_error,
    "predicted_rotation_error_rad": predicted_rotation_error,
    "actual_rotation_error_rad": rotation_error(
        pose[:3, :3], R_target
    ),
    "remaining_rotation_to_horizontal_grip_rad": rotation_error(
        pose[:3, :3], R_goal
    ),
    "largest_requested_joint_change_rad": largest_change,
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "maximum_arm_tracking_error_rad": (
        max(abs(q_actual[name] - targets[name]) for name in joints)
        if phase == "partial_pinch_reorientation" else None
    ),
    "gap_m": gap,
    "pinch_axis_world": (gap_vector / max(gap, 1e-9)).tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "goal_hand_rotation": R_goal.tolist(),
    "tips_world": {name: point.tolist() for name, point in tips.items()},
    "right_arm_joints": {name: q_actual[name] for name in joints},
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "partial_pinch_reorientation", "sim_time": 66.4, "midpoint_target": [-0.19392329041384854, -0.19461262535906773, 1.245], "midpoint_actual": [-0.1947541919438312, -0.194017918327784, 1.240423655955551], "correction_needed_xyz": [0.0008309015299826639, -0.0005947070312837255, 0.0045763440444490655], "actual_position_error_m": 0.004689029603100226, "predicted_position_error_m": 6.320013691639805e-06, "predicted_rotation_error_rad": 0.0, "actual_rotation_error_rad": 0.011982856832962773, "remaining_rotation_to_horizontal_grip_rad": 2.441837523930894, "largest_requested_joint_change_rad": 0.35175196792204516, "clearance_ok": true, "minimum_predicted_clearance_m": 0.14056786057745052, "maximum_arm_tracking_error_rad": 0.005751387079835524, "gap_m": 0.07289839067858363, "pinch_axis_world": [-0.6679226373555818, 0.294962221782562, 0.6832837172281062], "hand_base_world": [-0.3157582003519398, -0.2452018984895347, 1.228745661129965], "hand_rotation": [[0.2543003648754959, 0.29322562486502884, 0.9216019332052615], [0.7636300718544352, -0.6456325276965472, -0.005290155463945822], [0.5934649050707623, 0.7051081675234836, -0.38810056401503246]], "goal_hand_rotation": [[-0.4607657818786759, -0.09771513921759616, 0.8821262074201277], [-0.16823975257262871, 0.9855161637201061, 0.021290295928091105], [-0.8714300200842481, -0.13859885502445837, -0.47053169657513627]], "tips_world": {"thumb": [-0.21909943462433976, -0.1832667826883199, 1.2653287976369558], "index": [-0.17040894926332262, -0.20476905396724812, 1.2155185142741465], "middle": [-0.18420913442179893, -0.2041254385003117, 1.2032156148806694], "ring": [-0.1889309286652371, -0.20163891808057807, 1.1812247255153048], "pinky": [-0.19890099804169126, -0.18752737742920603, 1.1728044883094766]}, "right_arm_joints": {"right_shoulder_pitch_joint": -0.5839, "right_shoulder_roll_joint": -0.7119, "right_shoulder_yaw_joint": 0.0109, "right_elbow_joint": -0.2134, "right_wrist_roll_joint": 1.5776, "right_wrist_pitch_joint": 0.33, "right_wrist_yaw_joint": -0.7515}, "objects": {"orange_cube": {"position": [-0.0617, -0.1476, 1.0682], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 5

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

pose0 = kin.fk(q0, base)
R0 = pose0[:3, :3]
thumb0 = kin.position(q0, "right_thumb_DP")
index0 = kin.position(q0, "right_index_DP")
center0 = (thumb0 + index0) / 2.0
offset = R0.T @ (center0 - pose0[:3, 3])

pinch_axis = thumb0 - index0
pinch_axis /= np.linalg.norm(pinch_axis)
palm_direction = pose0[:3, 3] - center0
palm_up = palm_direction - np.dot(palm_direction, pinch_axis) * pinch_axis
palm_up /= np.linalg.norm(palm_up)

vertical = np.array([0.0, 0.0, 1.0])
rotation_axis = np.cross(palm_up, vertical)
sine = float(np.linalg.norm(rotation_axis))
cosine = float(np.clip(np.dot(palm_up, vertical), -1.0, 1.0))
angle = float(np.arctan2(sine, cosine))

if sine > 1e-8:
    rotation_axis /= sine
elif cosine < 0.0:
    rotation_axis = pinch_axis.copy()
else:
    rotation_axis = np.array([1.0, 0.0, 0.0])

K = np.array([
    [0.0, -rotation_axis[2], rotation_axis[1]],
    [rotation_axis[2], 0.0, -rotation_axis[0]],
    [-rotation_axis[1], rotation_axis[0], 0.0]
])

def rotated_hand(theta):
    increment = (
        np.eye(3) + np.sin(theta) * K
        + (1.0 - np.cos(theta)) * (K @ K)
    )
    return increment @ R0

R_goal = rotated_hand(angle)
R_target = rotated_hand(min(angle, 0.60))
target = center0.copy()
target[2] = max(1.250, float(center0[2]))

def rotation_error(A, B):
    return float(np.arccos(np.clip(
        (np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0
    )))

def residual(q):
    pose = kin.fk(q, base)
    R = pose[:3, :3]
    p = kin.position(q, base, tuple(offset))
    orientation = 0.5 * sum(
        (np.cross(R[:, k], R_target[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((target - p, 0.12 * orientation))

candidate = dict(q0)
for iteration in range(100):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
        break
    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(candidate)
        lo, hi = kin.limits[name]
        delta = 1e-4 if probe[name] + 1e-4 <= hi else -1e-4
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    dq = -J.T @ np.linalg.solve(
        J @ J.T + 0.003**2 * np.eye(6), error
    )
    dq *= min(1.0, 0.12 / max(float(np.max(np.abs(dq))), 1e-9))

    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1):
        trial = dict(candidate)
        for name, change in zip(joints, dq):
            trial[name] = float(np.clip(
                trial[name] + scale * change, *kin.limits[name]
            ))
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error):
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {name: candidate[name] for name in joints}
position_error = float(np.linalg.norm(
    kin.position(candidate, base, tuple(offset)) - target
))
orientation_error = rotation_error(
    kin.fk(candidate, base)[:3, :3], R_target
)
largest_change = max(abs(targets[name] - q0[name]) for name in joints)

check_links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")
for fraction in np.linspace(0.0, 1.0, 31):
    check = dict(q0)
    check.update({
        name: q0[name] + float(fraction) * (value - q0[name])
        for name, value in targets.items()
    })
    for link in check_links:
        x, y, z = kin.position(check, link)
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.055:
                clearance_ok = False

executed = (
    np.isfinite(position_error)
    and position_error <= 0.008
    and orientation_error <= 0.06
    and largest_change <= 0.80
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.0)

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
tips = {
    finger: kin.position(q_actual, f"right_{finger}_DP")
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))
actual_axis = gap_vector / max(gap, 1e-9)
actual_palm_direction = pose[:3, 3] - center
actual_up = (
    actual_palm_direction
    - np.dot(actual_palm_direction, actual_axis) * actual_axis
)
actual_up /= np.linalg.norm(actual_up)

print(json.dumps({
    "phase": "palm_up_reorientation" if executed else "no_motion_geometry_check",
    "sim_time": obs["sim_time"],
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": orientation_error,
    "actual_rotation_error_rad": rotation_error(pose[:3, :3], R_target),
    "remaining_palm_up_rotation_rad": float(np.arccos(
        np.clip(actual_up[2], -1.0, 1.0)
    )),
    "largest_requested_joint_change_rad": largest_change,
    "maximum_arm_tracking_error_rad": (
        max(abs(q_actual[name] - targets[name]) for name in joints)
        if executed else None
    ),
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "gap_m": gap,
    "pinch_axis_world": actual_axis.tolist(),
    "palm_up_direction_world": actual_up.tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "goal_hand_rotation": R_goal.tolist(),
    "tips_world": {name: point.tolist() for name, point in tips.items()},
    "right_arm_joints": {name: q_actual[name] for name in joints},
    "right_arm_limits": {
        name: [float(v) for v in kin.limits[name]] for name in joints
    },
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "no_motion_geometry_check", "sim_time": 66.4, "midpoint_target": [-0.1947541919438312, -0.194017918327784, 1.25], "midpoint_actual": [-0.1947541919438312, -0.194017918327784, 1.240423655955551], "correction_needed_xyz": [0.0, 0.0, 0.009576344044448959], "actual_position_error_m": 0.009576344044448959, "predicted_position_error_m": 0.005555931658056474, "predicted_rotation_error_rad": 0.24510618197631973, "actual_rotation_error_rad": 0.5999996301507636, "remaining_palm_up_rotation_rad": 2.016597272554467, "largest_requested_joint_change_rad": 0.46849990940094, "maximum_arm_tracking_error_rad": null, "clearance_ok": true, "minimum_predicted_clearance_m": 0.13780448830947667, "gap_m": 0.07289839067858363, "pinch_axis_world": [-0.6679226373555818, 0.294962221782562, 0.6832837172281062], "palm_up_direction_world": [-0.6951238563506926, -0.5752269480713671, -0.43118068433621004], "hand_base_world": [-0.3157582003519398, -0.2452018984895347, 1.228745661129965], "hand_rotation": [[0.2543003648754959, 0.29322562486502884, 0.9216019332052615], [0.7636300718544352, -0.6456325276965472, -0.005290155463945822], [0.5934649050707623, 0.7051081675234836, -0.38810056401503246]], "goal_hand_rotation": [[-0.08598658025910431, 0.9881257623214665, -0.1273340998885296], [0.4820367714231633, -0.07059071085840189, -0.8733027657723774], [-0.8719214498899238, -0.13647192085836, -0.47024298306427526]], "tips_world": {"thumb": [-0.21909943462433976, -0.1832667826883199, 1.2653287976369558], "index": [-0.17040894926332262, -0.20476905396724812, 1.2155185142741465], "middle": [-0.18420913442179893, -0.2041254385003117, 1.2032156148806694], "ring": [-0.1889309286652371, -0.20163891808057807, 1.1812247255153048], "pinky": [-0.19890099804169126, -0.18752737742920603, 1.1728044883094766]}, "right_arm_joints": {"right_shoulder_pitch_joint": -0.5839, "right_shoulder_roll_joint": -0.7119, "right_shoulder_yaw_joint": 0.0109, "right_elbow_joint": -0.2134, "right_wrist_roll_joint": 1.5776, "right_wrist_pitch_joint": 0.33, "right_wrist_yaw_joint": -0.7515}, "right_arm_limits": {"right_shoulder_pitch_joint": [-2.618000030517578, 1.8329998254776], "right_shoulder_roll_joint": [-2.493999719619751, 0.5170000195503235], "right_shoulder_yaw_joint": [-2.618000030517578, 2.618000030517578], "right_elbow_joint": [-0.9860000014305115, 3.07099986076355], "right_wrist_roll_joint": [-2.618000030517578, 2.618000030517578], "right_wrist_pitch_joint": [-0.575999915599823, 0.575999915599823], "right_wrist_yaw_joint": [-1.21999990940094, 1.21999990940094]}, "objects": {"orange_cube": {"position": [-0.0674, -0.1482, 1.0586], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 6

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

pose0 = kin.fk(q0, base)
R0 = pose0[:3, :3]
thumb0 = kin.position(q0, "right_thumb_DP")
index0 = kin.position(q0, "right_index_DP")
center0 = (thumb0 + index0) / 2.0
offset = R0.T @ (center0 - pose0[:3, 3])

axis0 = thumb0 - index0
axis0 /= np.linalg.norm(axis0)
palm_up0 = pose0[:3, 3] - center0
palm_up0 -= np.dot(palm_up0, axis0) * axis0
palm_up0 /= np.linalg.norm(palm_up0)

vertical = np.array([0.0, 0.0, 1.0])
turn_axis = np.cross(palm_up0, vertical)
sine = float(np.linalg.norm(turn_axis))
angle = float(np.arctan2(sine, np.dot(palm_up0, vertical)))
if sine > 1e-8:
    turn_axis /= sine
else:
    turn_axis = axis0.copy()

theta = min(angle, 0.50)
K = np.array([
    [0.0, -turn_axis[2], turn_axis[1]],
    [turn_axis[2], 0.0, -turn_axis[0]],
    [-turn_axis[1], turn_axis[0], 0.0]
])
R_target = (
    np.eye(3) + np.sin(theta) * K
    + (1.0 - np.cos(theta)) * (K @ K)
) @ R0

target = center0 + np.array([-0.060, 0.0, 0.0])
target[2] = max(1.250, float(center0[2]))

def rotation_error(A, B):
    return float(np.arccos(np.clip(
        (np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0
    )))

def residual(q):
    pose = kin.fk(q, base)
    R = pose[:3, :3]
    orientation = 0.5 * sum(
        (np.cross(R[:, k], R_target[:, k]) for k in range(3)),
        np.zeros(3)
    )
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.12 * orientation
    ))

# Solve only the next pose, accounting for joints at their limits.
lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.85) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.85) for n in joints
])
candidate = dict(q0)

for iteration in range(140):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
        break

    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(candidate)
        delta = 1e-4
        if probe[name] + delta > kin.limits[name][1]:
            delta = -delta
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    values = np.array([candidate[n] for n in joints])
    free = np.ones(len(joints), dtype=bool)
    dq = np.zeros(len(joints))

    for active_iteration in range(len(joints) + 1):
        dq[:] = 0.0
        if not np.any(free):
            break
        J_free = J[:, free]
        dq[free] = -J_free.T @ np.linalg.solve(
            J_free @ J_free.T + 0.003**2 * np.eye(6), error
        )
        blocked = free & (
            ((values <= lower + 1e-5) & (dq < 0.0))
            | ((values >= upper - 1e-5) & (dq > 0.0))
        )
        if not np.any(blocked):
            break
        free[blocked] = False

    dq *= min(1.0, 0.10 / max(float(np.max(np.abs(dq))), 1e-9))
    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1, 0.03):
        proposed = np.clip(values + scale * dq, lower, upper)
        trial = dict(candidate)
        trial.update({n: float(v) for n, v in zip(joints, proposed)})
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error) - 1e-9:
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {n: float(candidate[n]) for n in joints}
position_error = float(np.linalg.norm(
    kin.position(candidate, base, tuple(offset)) - target
))
orientation_error = rotation_error(
    kin.fk(candidate, base)[:3, :3], R_target
)
largest_change = max(abs(targets[n] - q0[n]) for n in joints)

check_links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")

for fraction in np.linspace(0.0, 1.0, 41):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for link in check_links:
        point = np.asarray(kin.position(check, link))
        if not np.all(np.isfinite(point)):
            clearance_ok = False
            continue
        x, y, z = point
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.060:
                clearance_ok = False

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(orientation_error)
    and position_error <= 0.007
    and orientation_error <= 0.06
    and largest_change <= 0.851
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.0)

q_actual = obs["joint_pos"]
pose = kin.fk(q_actual, base)
tips = {
    finger: np.asarray(kin.position(q_actual, f"right_{finger}_DP"))
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))
pinch_axis = gap_vector / max(gap, 1e-9)
palm_up = pose[:3, 3] - center
palm_up -= np.dot(palm_up, pinch_axis) * pinch_axis
palm_up /= max(float(np.linalg.norm(palm_up)), 1e-9)

print(json.dumps({
    "phase": (
        "retracted_and_partially_reoriented"
        if executed else "no_motion_geometry_check"
    ),
    "sim_time": obs["sim_time"],
    "midpoint_start": center0.tolist(),
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": position_error,
    "predicted_rotation_error_rad": orientation_error,
    "actual_rotation_error_rad": rotation_error(pose[:3, :3], R_target),
    "remaining_palm_up_rotation_rad": float(np.arccos(
        np.clip(palm_up[2], -1.0, 1.0)
    )),
    "largest_requested_joint_change_rad": largest_change,
    "maximum_arm_tracking_error_rad": (
        max(abs(q_actual[n] - targets[n]) for n in joints)
        if executed else None
    ),
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "gap_m": gap,
    "pinch_axis_world": pinch_axis.tolist(),
    "palm_up_direction_world": palm_up.tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {n: p.tolist() for n, p in tips.items()},
    "right_arm_joints": {n: q_actual[n] for n in joints},
    "requested_arm_joints": targets,
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "retracted_and_partially_reoriented", "sim_time": 69.4, "midpoint_start": [-0.1947541919438312, -0.194017918327784, 1.240423655955551], "midpoint_target": [-0.2547541919438312, -0.194017918327784, 1.25], "midpoint_actual": [-0.25617158725860456, -0.19332115197107647, 1.2468585738035254], "correction_needed_xyz": [0.001417395314773362, -0.00069676635670754, 0.003141426196474617], "actual_position_error_m": 0.0035161131071224025, "predicted_position_error_m": 1.2057206363898328e-06, "predicted_rotation_error_rad": 0.0, "actual_rotation_error_rad": 0.010210436656556339, "remaining_palm_up_rotation_rad": 1.5103845690083606, "largest_requested_joint_change_rad": 0.7360938109133015, "maximum_arm_tracking_error_rad": 0.004866227648392285, "clearance_ok": true, "minimum_predicted_clearance_m": 0.13780448830947667, "gap_m": 0.07284248592378302, "pinch_axis_world": [-0.3789470660282495, 0.526802913783171, 0.7608402008162704], "palm_up_direction_world": [-0.7669344800983244, -0.6388789872973705, 0.060375018229390086], "hand_base_world": [-0.3690257865800696, -0.2386672118894397, 1.2979686910963053], "hand_rotation": [[0.4078642623681191, 0.5793575772920784, 0.7056851645225303], [0.892937625526045, -0.41440672775436216, -0.17586838237398628], [0.19054998385453822, 0.701863247211201, -0.6863518900272318]], "tips_world": {"thumb": [-0.2699733104201154, -0.17413433505514722, 1.274569319612629], "index": [-0.24236986409709377, -0.21250796888700574, 1.2191478279944217], "middle": [-0.25981092296896563, -0.21486968259499384, 1.2134115443029168], "ring": [-0.2726277584317521, -0.21895318015439946, 1.1952204663951047], "pinky": [-0.28592762842672437, -0.20755514422033647, 1.1873602300639452]}, "right_arm_joints": {"right_shoulder_pitch_joint": -0.7806, "right_shoulder_roll_joint": -1.4451, "right_shoulder_yaw_joint": 0.4424, "right_elbow_joint": -0.5668, "right_wrist_roll_joint": 2.2357, "right_wrist_pitch_joint": 0.1061, "right_wrist_yaw_joint": -1.2201}, "requested_arm_joints": {"right_shoulder_pitch_joint": -0.7837759556492387, "right_shoulder_roll_joint": -1.4479938109133015, "right_shoulder_yaw_joint": 0.44005015053386043, "right_elbow_joint": -0.5673605034556286, "right_wrist_roll_joint": 2.233350639403125, "right_wrist_pitch_joint": 0.10123377235160771, "right_wrist_yaw_joint": -1.21999990940094}, "objects": {"orange_cube": {"position": [-0.0662, -0.1422, 1.0655], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

## Turn 7

```python
import json

obs = robot.observe()
q0 = dict(obs["joint_pos"])
base = "right_hand_C_MC"
joints = list(ARM_JOINTS["right"])
fingers = ("thumb", "index", "middle", "ring", "pinky")

pose0 = kin.fk(q0, base)
R0 = pose0[:3, :3]
thumb0 = kin.position(q0, "right_thumb_DP")
index0 = kin.position(q0, "right_index_DP")
center0 = (thumb0 + index0) / 2.0
offset = R0.T @ (center0 - pose0[:3, 3])

axis0 = thumb0 - index0
axis0 /= np.linalg.norm(axis0)
up0 = pose0[:3, 3] - center0
up0 -= np.dot(up0, axis0) * axis0
up0 /= np.linalg.norm(up0)
up_local = R0.T @ up0

vertical = np.array([0.0, 0.0, 1.0])
angle0 = float(np.arccos(np.clip(up0[2], -1.0, 1.0)))
step = min(0.60, angle0)
toward_vertical = vertical - np.dot(vertical, up0) * up0
if np.linalg.norm(toward_vertical) > 1e-8:
    toward_vertical /= np.linalg.norm(toward_vertical)
    up_target = np.cos(step) * up0 + np.sin(step) * toward_vertical
else:
    up_target = up0.copy()

target = center0.copy()
target[2] = max(1.250, float(center0[2]))

# Position plus palm-up direction leaves rotation about that direction free.
def residual(q):
    pose = kin.fk(q, base)
    return np.concatenate((
        target - kin.position(q, base, tuple(offset)),
        0.12 * (up_target - pose[:3, :3] @ up_local)
    ))

lower = np.array([
    max(float(kin.limits[n][0]), q0[n] - 0.80) for n in joints
])
upper = np.array([
    min(float(kin.limits[n][1]), q0[n] + 0.80) for n in joints
])
candidate = dict(q0)
candidate.update({
    n: float(v)
    for n, v in zip(
        joints, np.clip([q0[n] for n in joints], lower, upper)
    )
})

for iteration in range(140):
    error = residual(candidate)
    if np.linalg.norm(error) < 0.0004:
        break

    J = np.zeros((6, len(joints)))
    for column, name in enumerate(joints):
        probe = dict(candidate)
        delta = 1e-4
        if probe[name] + delta > kin.limits[name][1]:
            delta = -delta
        probe[name] += delta
        J[:, column] = (residual(probe) - error) / delta

    values = np.array([candidate[n] for n in joints])
    free = np.ones(len(joints), dtype=bool)
    dq = np.zeros(len(joints))

    for active_iteration in range(len(joints) + 1):
        dq[:] = 0.0
        if not np.any(free):
            break
        J_free = J[:, free]
        dq[free] = -np.linalg.solve(
            J_free.T @ J_free + 0.003**2 * np.eye(int(free.sum())),
            J_free.T @ error
        )
        blocked = free & (
            ((values <= lower + 1e-5) & (dq < 0.0))
            | ((values >= upper - 1e-5) & (dq > 0.0))
        )
        if not np.any(blocked):
            break
        free[blocked] = False

    dq *= min(1.0, 0.10 / max(float(np.max(np.abs(dq))), 1e-9))
    improved = False
    for scale in (1.0, 0.5, 0.25, 0.1, 0.03):
        proposed = np.clip(values + scale * dq, lower, upper)
        trial = dict(candidate)
        trial.update({n: float(v) for n, v in zip(joints, proposed)})
        if np.linalg.norm(residual(trial)) < np.linalg.norm(error) - 1e-9:
            candidate = trial
            improved = True
            break
    if not improved:
        break

targets = {n: float(candidate[n]) for n in joints}
position_error = float(np.linalg.norm(
    kin.position(candidate, base, tuple(offset)) - target
))
predicted_up = kin.fk(candidate, base)[:3, :3] @ up_local
direction_error = float(np.arccos(np.clip(
    np.dot(predicted_up, up_target), -1.0, 1.0
)))
largest_change = max(abs(targets[n] - q0[n]) for n in joints)

check_links = [
    base, "right_wrist_yaw_link", "right_elbow_link",
    *[f"right_{finger}_DP" for finger in fingers]
]
clearance_ok = True
minimum_clearance = float("inf")
for fraction in np.linspace(0.0, 1.0, 41):
    check = dict(q0)
    check.update({
        n: q0[n] + float(fraction) * (targets[n] - q0[n])
        for n in joints
    })
    for link in check_links:
        point = np.asarray(kin.position(check, link))
        if not np.all(np.isfinite(point)):
            clearance_ok = False
            continue
        x, y, z = point
        if -0.25 <= x <= 0.33 and abs(y) <= 0.47:
            clearance = float(z - 1.035)
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0.060:
                clearance_ok = False

executed = bool(
    np.isfinite(position_error)
    and np.isfinite(direction_error)
    and position_error <= 0.007
    and direction_error <= 0.06
    and largest_change <= 0.801
    and clearance_ok
)
if executed:
    obs = robot.move_joints(targets, duration=3.0)

qa = obs["joint_pos"]
pose = kin.fk(qa, base)
tips = {
    finger: np.asarray(kin.position(qa, f"right_{finger}_DP"))
    for finger in fingers
}
center = (tips["thumb"] + tips["index"]) / 2.0
gap_vector = tips["thumb"] - tips["index"]
gap = float(np.linalg.norm(gap_vector))
axis = gap_vector / max(gap, 1e-9)
up = pose[:3, 3] - center
up -= np.dot(up, axis) * axis
up /= max(float(np.linalg.norm(up)), 1e-9)

print(json.dumps({
    "phase": "palm_reoriented_with_free_yaw" if executed else "no_motion_geometry_check",
    "sim_time": obs["sim_time"],
    "midpoint_target": target.tolist(),
    "midpoint_actual": center.tolist(),
    "correction_needed_xyz": (target - center).tolist(),
    "actual_position_error_m": float(np.linalg.norm(target - center)),
    "predicted_position_error_m": position_error,
    "predicted_palm_direction_error_rad": direction_error,
    "actual_palm_direction_error_rad": float(np.arccos(np.clip(
        np.dot(up, up_target), -1.0, 1.0
    ))),
    "remaining_palm_up_rotation_rad": float(np.arccos(np.clip(
        up[2], -1.0, 1.0
    ))),
    "largest_requested_joint_change_rad": largest_change,
    "maximum_arm_tracking_error_rad": (
        max(abs(qa[n] - targets[n]) for n in joints) if executed else None
    ),
    "clearance_ok": clearance_ok,
    "minimum_predicted_clearance_m": (
        minimum_clearance if np.isfinite(minimum_clearance) else None
    ),
    "gap_m": gap,
    "pinch_axis_world": axis.tolist(),
    "palm_up_direction_world": up.tolist(),
    "hand_base_world": pose[:3, 3].tolist(),
    "hand_rotation": pose[:3, :3].tolist(),
    "tips_world": {n: p.tolist() for n, p in tips.items()},
    "right_arm_joints": {n: qa[n] for n in joints},
    "requested_arm_joints": targets,
    "objects": obs["perceived_objects"]
}))
```

Output:
```
{"phase": "no_motion_geometry_check", "sim_time": 69.4, "midpoint_target": [-0.25617158725860456, -0.19332115197107647, 1.25], "midpoint_actual": [-0.25617158725860456, -0.19332115197107647, 1.2468585738035254], "correction_needed_xyz": [0.0, 0.0, 0.003141426196474617], "actual_position_error_m": 0.003141426196474617, "predicted_position_error_m": 0.0030546599723257676, "predicted_palm_direction_error_rad": 0.08357342564109517, "actual_palm_direction_error_rad": 0.6, "remaining_palm_up_rotation_rad": 1.5103845690083606, "largest_requested_joint_change_rad": 0.8, "maximum_arm_tracking_error_rad": null, "clearance_ok": true, "minimum_predicted_clearance_m": 0.18414782799442175, "gap_m": 0.07284248592378302, "pinch_axis_world": [-0.3789470660282495, 0.526802913783171, 0.7608402008162704], "palm_up_direction_world": [-0.7669344800983244, -0.6388789872973705, 0.060375018229390086], "hand_base_world": [-0.3690257865800696, -0.2386672118894397, 1.2979686910963053], "hand_rotation": [[0.4078642623681191, 0.5793575772920784, 0.7056851645225303], [0.892937625526045, -0.41440672775436216, -0.17586838237398628], [0.19054998385453822, 0.701863247211201, -0.6863518900272318]], "tips_world": {"thumb": [-0.2699733104201154, -0.17413433505514722, 1.274569319612629], "index": [-0.24236986409709377, -0.21250796888700574, 1.2191478279944217], "middle": [-0.25981092296896563, -0.21486968259499384, 1.2134115443029168], "ring": [-0.2726277584317521, -0.21895318015439946, 1.1952204663951047], "pinky": [-0.28592762842672437, -0.20755514422033647, 1.1873602300639452]}, "right_arm_joints": {"right_shoulder_pitch_joint": -0.7806, "right_shoulder_roll_joint": -1.4451, "right_shoulder_yaw_joint": 0.4424, "right_elbow_joint": -0.5668, "right_wrist_roll_joint": 2.2357, "right_wrist_pitch_joint": 0.1061, "right_wrist_yaw_joint": -1.2201}, "requested_arm_joints": {"right_shoulder_pitch_joint": -1.4743566563698831, "right_shoulder_roll_joint": -1.6083942510871974, "right_shoulder_yaw_joint": 1.2424, "right_elbow_joint": -0.7370681530433644, "right_wrist_roll_joint": 1.4357, "right_wrist_pitch_joint": 0.575999915599823, "right_wrist_yaw_joint": -1.21999990940094}, "objects": {"orange_cube": {"position": [-0.0625, -0.1592, 1.0653], "size_m": 0.05, "source": "vision estimate (noisy)"}}}
```

# Latest observation

```json
{"sim_time": 69.4, "perceived_objects": {"orange_cube": {"position": [-0.06, -0.1405, 1.0619], "size_m": 0.05, "source": "vision estimate (noisy)"}}, "bodies": {"left_hand_C_MC": [-0.4917, 0.2308, 1.108], "right_hand_C_MC": [-0.369, -0.2387, 1.298], "left_thumb_DP": [-0.3699, 0.25, 1.1], "left_index_DP": [-0.3591, 0.2536, 1.0648], "left_middle_DP": [-0.3667, 0.242, 1.0471], "left_ring_DP": [-0.3734, 0.2276, 1.0292], "left_pinky_DP": [-0.3761, 0.2088, 1.0334], "right_thumb_DP": [-0.27, -0.1741, 1.2746], "right_index_DP": [-0.2424, -0.2125, 1.2191], "right_middle_DP": [-0.2598, -0.2149, 1.2134], "right_ring_DP": [-0.2727, -0.219, 1.1952], "right_pinky_DP": [-0.286, -0.2076, 1.1873], "pelvis": [-0.8, 0.0, 0.9297], "torso_link": [-0.8, 0.0, 1.0527], "head_pitch_link": [-0.6484, -0.0194, 1.4463], "left_elbow_link": [-0.7654, 0.1779, 1.1507], "right_elbow_link": [-0.5771, -0.3989, 1.3622], "left_wrist_yaw_link": [-0.53, 0.2202, 1.1499], "right_wrist_yaw_link": [-0.41, -0.2286, 1.3381]}, "hand_quat_xyzw": {"left_hand_C_MC": [-0.9286, 0.0217, -0.3546, 0.1076], "right_hand_C_MC": [0.7919, 0.4648, 0.2829, 0.2771]}, "joint_pos": {"waist_yaw_joint": -0.0, "waist_roll_joint": 0.0013, "waist_pitch_joint": 0.3679, "head_pitch_joint": 0.0005, "head_yaw_joint": 0.0, "left_shoulder_pitch_joint": 0.0332, "left_shoulder_roll_joint": -0.1298, "left_shoulder_yaw_joint": 0.3301, "left_elbow_joint": -0.4946, "left_wrist_roll_joint": -1.3848, "left_wrist_pitch_joint": 0.3315, "left_wrist_yaw_joint": 0.8452, "left_index_MCP_FE": 0.9626, "left_index_MCP_AA": 0.3024, "left_index_PIP": 0.523, "left_index_DIP": 0.0299, "left_middle_MCP_FE": 0.5166, "left_middle_MCP_AA": 0.3085, "left_middle_PIP": 1.3205, "left_middle_DIP": 1.342, "left_pinky_CMC": 0.099, "left_pinky_MCP_FE": 0.0981, "left_pinky_MCP_AA": 0.2999, "left_pinky_PIP": 1.6298, "left_pinky_DIP": 1.2, "left_ring_MCP_FE": 0.0982, "left_ring_MCP_AA": 0.3, "left_ring_PIP": 1.5497, "left_ring_DIP": 1.2, "left_thumb_CMC_FE": 1.8326, "left_thumb_CMC_AA": 0.1646, "left_thumb_MCP_FE": -0.4925, "left_thumb_MCP_AA": 0.0682, "left_thumb_IP": 0.0301, "right_shoulder_pitch_joint": -0.7806, "right_shoulder_roll_joint": -1.4451, "right_shoulder_yaw_joint": 0.4424, "right_elbow_joint": -0.5668, "right_wrist_roll_joint": 2.2357, "right_wrist_pitch_joint": 0.1061, "right_wrist_yaw_joint": -1.2201, "right_index_MCP_FE": 0.7503, "right_index_MCP_AA": 0.3116, "right_index_PIP": 0.4553, "right_index_DIP": 0.03, "right_middle_MCP_FE": 0.447, "right_middle_MCP_AA": 0.3065, "right_middle_PIP": 1.3852, "right_middle_DIP": 1.3497, "right_pinky_CMC": 0.1004, "right_pinky_MCP_FE": 0.099, "right_pinky_MCP_AA": 0.301, "right_pinky_PIP": 1.5497, "right_pinky_DIP": 1.2, "right_ring_MCP_FE": 0.0991, "right_ring_MCP_AA": 0.3011, "right_ring_PIP": 1.5497, "right_ring_DIP": 1.2, "right_thumb_CMC_FE": 1.8769, "right_thumb_CMC_AA": -0.0635, "right_thumb_MCP_FE": -0.4927, "right_thumb_MCP_AA": 0.3187, "right_thumb_IP": 0.0301}}
```
