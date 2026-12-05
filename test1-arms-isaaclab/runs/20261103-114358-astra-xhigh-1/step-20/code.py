from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import json

TABLE_Z = 1.035
LINK = "right_hand_C_MC"
ARM = list(ARM_JOINTS["right"])
INDEX = list(HAND_JOINTS["right"]["index"])
TIPS = [f"right_{f}_DP" for f in ("thumb", "index", "middle", "ring", "pinky")]
CHECKED = [LINK, "right_wrist_yaw_link", "right_elbow_link"] + TIPS


class StopAttempt(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise StopAttempt(reason)


def measure(first):
    observations = [first] + [robot.observe() for _ in range(14)]
    points = [
        o["perceived_objects"]["orange_cube"]["position"]
        for o in observations
        if "orange_cube" in o["perceived_objects"]
    ]
    require(len(points) >= 8, "Insufficient cube observations to continue safely.")
    return observations[-1], np.median(np.asarray(points, dtype=float), axis=0)


def solve_arm(q0, point_link, goal, rotation):
    def features(q):
        pose = kin.fk(q, LINK)
        return np.r_[
            kin.position(q, point_link),
            0.10 * pose[:3, 0],
            0.10 * pose[:3, 1],
        ]

    desired = np.r_[goal, 0.10 * rotation[:, 0], 0.10 * rotation[:, 1]]
    q = dict(q0)
    best, best_error = dict(q), float("inf")
    for _ in range(150):
        current = features(q)
        error = desired - current
        norm = float(np.linalg.norm(error))
        if norm < best_error:
            best, best_error = dict(q), norm
        if norm < 0.0002:
            break
        jacobian = np.empty((9, len(ARM)))
        for column, name in enumerate(ARM):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (features(perturbed) - current) / 1e-4
        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.006**2 * np.eye(len(ARM)),
            jacobian.T @ error,
        )
        step *= min(1.0, 0.04 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(ARM, step):
            q[name] = float(np.clip(q[name] + change, *kin.limits[name]))
    return best


def path_clear(q0, targets, cube=None, size=None, upward=False):
    minimum_z = float("inf")
    for fraction in np.linspace(0.0, 1.0, 41):
        q = dict(q0)
        for name, target in targets.items():
            q[name] += fraction * (target - q0[name])
        for body in CHECKED:
            point = kin.position(q, body)
            if -0.25 <= point[0] <= 0.33 and abs(point[1]) <= 0.47:
                minimum_z = min(minimum_z, float(point[2]))
            if body in TIPS:
                if upward:
                    delta = point - kin.position(q0, body)
                    if delta[2] < -0.003 or np.linalg.norm(delta[:2]) > 0.016:
                        return False
                if cube is not None and point[2] < TABLE_Z + size + 0.010:
                    if np.all(np.abs(point[:2] - cube[:2]) < size / 2 + 0.004):
                        return False
    return minimum_z >= TABLE_Z + 0.017


def move_arm(obs, point_link, goals, rotation, cube=None, size=None, upward=False):
    q0 = dict(obs["joint_pos"])
    selected = None
    for goal in goals:
        predicted = solve_arm(q0, point_link, goal, rotation)
        pose = kin.fk(predicted, LINK)
        position_error = np.linalg.norm(kin.position(predicted, point_link) - goal)
        rotation_error = np.arccos(np.clip(
            (np.trace(rotation.T @ pose[:3, :3]) - 1.0) / 2.0, -1.0, 1.0
        ))
        targets = {name: float(predicted[name]) for name in ARM}
        if (
            position_error <= 0.003
            and rotation_error <= 0.035
            and max(abs(targets[n] - q0[n]) for n in ARM) <= 0.45
            and path_clear(q0, targets, cube, size, upward)
        ):
            selected = targets, goal
            break

    require(selected is not None, "No arm correction passed the geometric checks.")
    targets, goal = selected
    obs, measured_cube = measure(robot.move_joints(targets, duration=1.8))
    actual = kin.position(obs["joint_pos"], point_link)
    error = actual - goal
    print("arm_observed", {
        "sim_time": float(obs["sim_time"]),
        "point": point_link,
        "actual_position_m": actual.tolist(),
        "goal_error_m": error.tolist(),
        "cube_median": measured_cube.tolist(),
    })
    require(np.linalg.norm(error) <= 0.014, "Arm tracking error exceeded 14 mm.")
    require(
        min(float(obs["bodies"][tip][2]) for tip in TIPS) >= TABLE_Z + 0.014,
        "Observed fingertip clearance became insufficient.",
    )
    return obs, measured_cube, targets, error


def solve_index(q0, goal):
    bounds = {}
    for name in INDEX:
        lo, hi = kin.limits[name]
        if name.endswith("MCP_FE"):
            lo, hi = max(lo, 0.25), min(hi, 1.10)
        elif name.endswith("MCP_AA"):
            lo, hi = max(lo, -0.20), min(hi, 0.60)
        elif name.endswith("PIP"):
            lo, hi = max(lo, 0.0), min(hi, 0.85)
        elif name.endswith("DIP"):
            lo, hi = max(lo, 0.0), min(hi, 0.35)
        bounds[name] = lo, hi

    q = dict(q0)
    best, best_error = dict(q), float("inf")
    for _ in range(140):
        current = kin.position(q, "right_index_DP")
        error = goal - current
        norm = float(np.linalg.norm(error))
        if norm < best_error:
            best, best_error = dict(q), norm
        if norm < 0.0004:
            break
        jacobian = np.empty((3, len(INDEX)))
        for column, name in enumerate(INDEX):
            perturbed = dict(q)
            perturbed[name] += 1e-4
            jacobian[:, column] = (
                kin.position(perturbed, "right_index_DP") - current
            ) / 1e-4
        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.004**2 * np.eye(len(INDEX)),
            jacobian.T @ error,
        )
        step *= min(1.0, 0.05 / max(float(np.max(np.abs(step))), 1e-9))
        for name, change in zip(INDEX, step):
            q[name] = float(np.clip(q[name] + change, *bounds[name]))
    require(best_error <= 0.006, "Could not position the index for an opposing pinch.")
    return {name: float(best[name]) for name in INDEX}


def grip_geometry(obs, cube):
    thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
    index = np.asarray(obs["bodies"]["right_index_DP"], dtype=float)
    gap = float(np.linalg.norm(index - thumb))
    print("grip_observed", {
        "thumb_minus_cube_m": (thumb - cube).tolist(),
        "index_minus_cube_m": (index - cube).tolist(),
        "tip_gap_m": gap,
    })
    return bool(
        thumb[0] < cube[0] - 0.012
        and index[0] > cube[0] + 0.012
        and max(abs(thumb[1] - cube[1]), abs(index[1] - cube[1])) < 0.026
        and max(abs(thumb[2] - cube[2]), abs(index[2] - cube[2])) < 0.023
        and np.linalg.norm((thumb + index) / 2 - cube) < 0.028
        and 0.035 < gap < 0.085
    )


def run():
    obs, cube = measure(robot.observe())
    size = float(obs["perceived_objects"]["orange_cube"]["size_m"])
    require(
        abs(cube[2] - (TABLE_Z + size / 2)) < 0.020,
        "Cube resting position is uncertain.",
    )
    rotation = kin.fk(obs["joint_pos"], LINK)[:3, :3].copy()
    original_cube = cube.copy()
    compensation = np.zeros(3)

    # Bring the thumb beside the cube's negative-x face at gripping height.
    for _ in range(2):
        desired_thumb = np.array([
            cube[0] - size / 2 - 0.008,
            cube[1],
            TABLE_Z + size / 2 + 0.003,
        ])
        goal = desired_thumb + compensation
        obs, cube, arm_targets, _ = move_arm(
            obs, "right_thumb_DP", [goal], rotation, cube, size
        )
        require(
            np.linalg.norm(cube - original_cube) < 0.020,
            "Cube moved substantially during alignment.",
        )
        actual_thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
        alignment_error = actual_thumb - desired_thumb
        if np.linalg.norm(alignment_error) <= 0.006:
            break
        compensation = np.clip(compensation - alignment_error, -0.008, 0.008)

    thumb = np.asarray(obs["bodies"]["right_thumb_DP"], dtype=float)
    require(
        size / 2 <= cube[0] - thumb[0] <= size / 2 + 0.016
        and abs(thumb[1] - cube[1]) <= 0.012
        and abs(thumb[2] - (TABLE_Z + size / 2)) <= 0.012,
        "Thumb alignment is insufficient for the final pinch.",
    )

    # Command modest geometric overlap; real contact should arrest the index.
    index_goal = np.array([
        cube[0] + size / 2 - 0.010,
        cube[1],
        TABLE_Z + size / 2 + 0.002,
    ])
    closure_start = dict(obs["joint_pos"])
    finger_targets = solve_index(closure_start, index_goal)
    closure_cube = cube.copy()

    for fraction in (0.65, 1.0):
        command = {
            name: float(closure_start[name] + fraction * (target - closure_start[name]))
            for name, target in finger_targets.items()
        }
        require(
            path_clear(obs["joint_pos"], command),
            "Finger closure would lose table clearance.",
        )
        obs, cube = measure(robot.move_joints(command, duration=1.0))
        print("closure_observed", {
            "fraction": fraction,
            "sim_time": float(obs["sim_time"]),
            "cube_median": cube.tolist(),
            "hand_position_m": obs["bodies"][LINK],
            "index_position_m": obs["bodies"]["right_index_DP"],
            "finger_tracking_error_rad": {
                n: float(obs["joint_pos"][n] - command[n]) for n in command
            },
        })
        require(
            np.linalg.norm(cube - closure_cube) <= 0.025,
            "Cube moved too far during closure.",
        )

    require(grip_geometry(obs, cube), "An opposing grasp could not be verified.")

    rotation = kin.fk(obs["joint_pos"], LINK)[:3, :3].copy()
    initial_pose = kin.fk(obs["joint_pos"], LINK)
    initial_relative = rotation.T @ (cube - initial_pose[:3, 3])
    slip_reference = initial_relative.copy()
    half_height_bound = np.sqrt(3.0) * size / 2.0
    target_z = TABLE_Z + 0.100 + half_height_bound + 0.015
    tightenings = 0

    # Each increment uses the observed pose and checks that the cube follows.
    for increment in range(16):
        if cube[2] >= target_z:
            break
        pose_before = kin.fk(obs["joint_pos"], LINK)
        cube_before = cube.copy()
        dz = min(
            0.015 if increment == 0 else 0.020,
            max(0.007, target_z - cube[2] + 0.003),
        )
        goals = [
            pose_before[:3, 3] + np.array([dx, 0.0, dz])
            for dx in (0.0, -0.005, -0.010)
        ]
        obs, cube, arm_targets, _ = move_arm(
            obs, LINK, goals, rotation, upward=True
        )
        pose_after = kin.fk(obs["joint_pos"], LINK)
        hand_motion = pose_after[:3, 3] - pose_before[:3, 3]
        cube_motion = cube - cube_before
        relative = pose_after[:3, :3].T @ (cube - pose_after[:3, 3])
        total_drift = float(np.linalg.norm(relative - initial_relative))
        vertical_slip = float(
            (pose_after[:3, :3] @ (relative - slip_reference))[2]
        )
        print("lift_observed", {
            "increment": increment + 1,
            "cube_displacement_m": cube_motion.tolist(),
            "hand_displacement_m": hand_motion.tolist(),
            "relative_drift_m": total_drift,
            "vertical_slip_m": vertical_slip,
            "conservative_bottom_clearance_m": float(
                cube[2] - half_height_bound - TABLE_Z - 0.008
            ),
        })
        require(
            hand_motion[2] >= 0.004
            and cube_motion[2] >= 0.002
            and np.linalg.norm(cube_motion - hand_motion) <= 0.017
            and total_drift <= 0.024
            and grip_geometry(obs, cube),
            "Cube following or grasp stability check failed during lifting.",
        )

        if vertical_slip < -0.006 and tightenings < 2:
            stronger = dict(finger_targets)
            for name, addition, cap in (
                ("right_index_MCP_FE", 0.030, 1.10),
                ("right_index_PIP", 0.025, 0.85),
            ):
                stronger[name] = float(np.clip(
                    min(stronger[name] + addition, cap), *kin.limits[name]
                ))
            require(
                path_clear(obs["joint_pos"], stronger),
                "Grip correction failed the clearance check.",
            )
            previous_cube = cube.copy()
            obs, cube = measure(robot.move_joints(stronger, duration=0.7))
            print("grip_correction_observed", {
                "cube_median": cube.tolist(),
                "hand_position_m": obs["bodies"][LINK],
                "index_position_m": obs["bodies"]["right_index_DP"],
            })
            require(
                cube[2] >= previous_cube[2] - 0.010 and grip_geometry(obs, cube),
                "Cube slipped during grip correction.",
            )
            finger_targets = stronger
            tightenings += 1
            pose = kin.fk(obs["joint_pos"], LINK)
            slip_reference = pose[:3, :3].T @ (cube - pose[:3, 3])

    def clearance(center):
        return float(center[2] - half_height_bound - TABLE_Z - 0.008)

    require(clearance(cube) >= 0.100, "Required lifting height was not reached.")

    # Preserve the commanded pinch pressure throughout a measured 2.2-second hold.
    hold_start = float(obs["sim_time"])
    hold_pose = kin.fk(obs["joint_pos"], LINK)
    hold_relative = hold_pose[:3, :3].T @ (cube - hold_pose[:3, 3])
    hold_command = dict(arm_targets)
    hold_command.update(finger_targets)

    for _ in range(2):
        obs, cube = measure(robot.move_joints(hold_command, duration=1.1))
        pose = kin.fk(obs["joint_pos"], LINK)
        relative = pose[:3, :3].T @ (cube - pose[:3, 3])
        print("hold_observed", {
            "elapsed_s": float(obs["sim_time"]) - hold_start,
            "cube_median": cube.tolist(),
            "conservative_bottom_clearance_m": clearance(cube),
            "hand_displacement_m": (pose[:3, 3] - hold_pose[:3, 3]).tolist(),
            "relative_cube_drift_m": float(np.linalg.norm(relative - hold_relative)),
        })
        require(
            clearance(cube) >= 0.100
            and np.linalg.norm(relative - hold_relative) <= 0.012
            and np.linalg.norm(pose[:3, 3] - hold_pose[:3, 3]) <= 0.010
            and grip_geometry(obs, cube),
            "Height or grasp stability was not maintained throughout the hold.",
        )

    require(float(obs["sim_time"]) - hold_start >= 2.0, "Hold duration was insufficient.")
    print("TASK_COMPLETE")


try:
    run()
except StopAttempt as error:
    print("TASK_FAILED: " + str(error))
