I’ll test the existing pinch with a small vertical lift and continue only if the cube follows the hand. Completion requires verified clearance and a two-second hold.

```python
import json

BASE = "right_hand_C_MC"
TABLE_Z = 1.035
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ARMS = list(ARM_JOINTS["right"])


class StopMotion(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise StopMotion(reason)


def read_scene():
    samples = []
    latest = None
    for _ in range(7):
        latest = robot.observe()
        obj = latest["perceived_objects"].get("orange_cube")
        if obj is not None:
            p = np.asarray(obj["position"], dtype=float)
            if p.shape == (3,) and np.all(np.isfinite(p)):
                samples.append(p)
    require(len(samples) >= 5, "Cube visibility is insufficient.")
    return latest, np.median(samples, axis=0), samples


def points(q):
    links = [
        BASE, "right_wrist_yaw_link", "right_elbow_link",
        *[f"right_{f}_DP" for f in FINGERS],
    ]
    return {link: np.asarray(kin.position(q, link)) for link in links}


def rotation_error(R, reference):
    return float(np.arccos(np.clip(
        (np.trace(R.T @ reference) - 1.0) / 2.0, -1.0, 1.0
    )))


def vertical_targets(obs, target, reference):
    q0 = dict(obs["joint_pos"])
    candidate = dict(q0)
    lower = np.array([
        max(kin.limits[n][0], q0[n] - 0.35) for n in ARMS
    ])
    upper = np.array([
        min(kin.limits[n][1], q0[n] + 0.35) for n in ARMS
    ])

    def residual(q):
        pose = kin.fk(q, BASE)
        rotation = 0.5 * sum(
            (np.cross(pose[:3, k], reference[:, k]) for k in range(3)),
            np.zeros(3),
        )
        return np.r_[target - pose[:3, 3], 0.15 * rotation]

    for _ in range(100):
        error = residual(candidate)
        if np.linalg.norm(error) < 0.0002:
            break
        J = np.zeros((6, len(ARMS)))
        for k, name in enumerate(ARMS):
            probe = dict(candidate)
            delta = 1e-4 if probe[name] + 1e-4 <= upper[k] else -1e-4
            probe[name] += delta
            J[:, k] = (residual(probe) - error) / delta

        dq = -J.T @ np.linalg.solve(
            J @ J.T + 0.003**2 * np.eye(6), error
        )
        dq *= min(1.0, 0.06 / max(np.max(np.abs(dq)), 1e-9))
        values = np.array([candidate[n] for n in ARMS])
        improved = False
        for scale in (1.0, 0.5, 0.25, 0.1):
            trial = dict(candidate)
            trial.update(dict(zip(
                ARMS,
                np.clip(values + scale * dq, lower, upper).astype(float),
            )))
            if np.linalg.norm(residual(trial)) < np.linalg.norm(error):
                candidate = trial
                improved = True
                break
        if not improved:
            break

    pose = kin.fk(candidate, BASE)
    require(
        np.linalg.norm(pose[:3, 3] - target) <= 0.003
        and rotation_error(pose[:3, :3], reference) <= 0.035,
        "A controlled vertical lift is outside the checked arm geometry.",
    )

    initial = points(q0)
    for fraction in np.linspace(0.0, 1.0, 31):
        q = dict(q0)
        q.update({
            n: float(q0[n] + fraction * (candidate[n] - q0[n]))
            for n in ARMS
        })
        for link, p in points(q).items():
            require(np.all(np.isfinite(p)), "Invalid arm geometry.")
            if -0.25 <= p[0] <= 0.33 and abs(p[1]) <= 0.47:
                require(
                    p[2] >= TABLE_Z + 0.020,
                    "Lift geometry lacks table clearance.",
                )
            if link == BASE or link.endswith("_DP"):
                require(
                    p[2] >= initial[link][2] - 0.003
                    and np.linalg.norm(p[:2] - initial[link][:2]) <= 0.009,
                    "Lift geometry introduces excessive sideways or downward motion.",
                )

    return {n: float(candidate[n]) for n in ARMS}


try:
    obs, cube0, samples0 = read_scene()
    pose0 = kin.fk(obs["joint_pos"], BASE)
    base0 = pose0[:3, 3].copy()
    reference = pose0[:3, :3].copy()
    initial_points = points(obs["joint_pos"])
    size = float(obs["perceived_objects"]["orange_cube"]["size_m"])
    require(0.045 <= size <= 0.055, "Unexpected cube dimensions.")
    require(
        abs(cube0[2] - (TABLE_Z + size / 2.0)) <= 0.015,
        "The initial cube height is inconsistent with the table.",
    )

    thumb = initial_points["right_thumb_DP"]
    index = initial_points["right_index_DP"]
    gap = float(np.linalg.norm(thumb - index))
    require(
        thumb[0] < cube0[0] < index[0]
        and 0.045 <= gap <= 0.090
        and np.linalg.norm((thumb + index) / 2.0 - cube0) <= 0.035,
        "The existing pinch does not bracket the cube sufficiently for a lift test.",
    )

    judgment = jev.ask({
        "cube_samples_m": [p.tolist() for p in samples0],
        "cube_median_m": cube0.tolist(),
        "thumb_tip_m": thumb.tolist(),
        "index_tip_m": index.tolist(),
        "tip_gap_m": gap,
        "vision_noise_m": 0.005,
        "previous_closure_tip_tracking_error_m": 0.00514,
        "previous_closure_response": (
            "The thumb moved outward slightly; the cube remained near the table. "
            "Contact is possible, but a grasp has not been demonstrated."
        ),
        "earlier_watchdog_stop": (
            "A finger closure was stopped after an apparent 14 mm downward "
            "cube reading; subsequent readings remained near table height."
        ),
        "proposed_action": (
            "Lift the right hand vertically by only 20 mm over 2 seconds, "
            "preserving orientation and existing finger targets. Keep the "
            "watchdog active. Continue only if measured cube motion follows "
            "the hand; do not tighten or retry a failed lift."
        ),
        "force_sensing_available": False,
    }, {
        "action": (
            "choice",
            "Does the available evidence support this bounded diagnostic lift?",
            {
                "probe": "Perform the small lift and inspect cube motion.",
                "hold": "Contact uncertainty makes even this lift inappropriate.",
            },
        )
    })
    print(json.dumps({"phase": "lift_reassessment", "judgment": judgment}))
    require(
        judgment["action"][0] == "probe",
        "A diagnostic lift was not supported; the grasp remains unverified.",
    )

    # The circumscribed radius bounds the cube's lowest corner even if tilted.
    radius = np.sqrt(3.0) * size / 2.0
    goal_center_z = TABLE_Z + 0.100 + radius + 0.020
    bias = np.zeros(3)
    reached = False
    command = None

    for step in range(6):
        before_base = kin.position(obs["joint_pos"], BASE)
        before_cube = cube0.copy() if step == 0 else cube.copy()
        dz = 0.020 if step == 0 else min(
            0.035, max(0.006, goal_center_z - before_cube[2])
        )
        desired = np.asarray(before_base) + np.array([0.0, 0.0, dz])
        target = desired + bias
        command = vertical_targets(obs, target, reference)

        log(
            "intent",
            intent=f"Lift the existing right-hand pinch vertically by {dz:.3f} m.",
            expected=(
                "Keep existing finger targets and hand orientation. The cube "
                "must rise with the hand. Stop after interruption, tracking "
                "failure, or evidence that the cube does not follow."
            ),
        )
        start_time = float(obs["sim_time"])
        moved = robot.move_joints(command, duration=2.0)
        elapsed = float(moved["sim_time"]) - start_time
        obs, cube, samples = read_scene()
        actual_pose = kin.fk(obs["joint_pos"], BASE)
        actual_base = actual_pose[:3, 3]
        hand_delta = actual_base - before_base
        cube_delta = cube - before_cube
        relative_error = (cube - cube0) - (actual_base - base0)
        correction = desired - actual_base

        print(json.dumps({
            "phase": "diagnostic_lift" if step == 0 else "verified_lift",
            "step": step + 1,
            "sim_time": obs["sim_time"],
            "elapsed_s": elapsed,
            "hand_base_m": actual_base.tolist(),
            "hand_delta_m": hand_delta.tolist(),
            "cube_median_m": cube.tolist(),
            "cube_delta_m": cube_delta.tolist(),
            "cube_motion_minus_hand_motion_m": relative_error.tolist(),
            "hand_correction_needed_m": correction.tolist(),
            "conservative_cube_clearance_m": float(
                cube[2] - radius - 0.010 - TABLE_Z
            ),
        }))

        require(elapsed >= 1.95, "The lift was interrupted; no retry attempted.")
        require(
            np.linalg.norm(correction) <= 0.008
            and hand_delta[2] >= dz - 0.008
            and rotation_error(actual_pose[:3, :3], reference) <= 0.060,
            "The arm did not track the checked lift sufficiently.",
        )
        require(
            cube_delta[2] >= max(0.006, hand_delta[2] - 0.012)
            and np.linalg.norm(relative_error) <= 0.016,
            "The cube did not reliably follow the right hand.",
        )

        # Compensate the measured arm tracking offset on the next increment.
        bias = np.clip(target - actual_base, -0.006, 0.006)
        if cube[2] >= goal_center_z - 0.003:
            reached = True
            break

    require(reached, "The verified lift did not reach the required clearance.")

    hold_start = float(obs["sim_time"])
    hold_base = kin.position(obs["joint_pos"], BASE)
    hold_cube = cube.copy()

    for interval in range(2):
        log(
            "intent",
            intent="Hold the lifted cube with the existing right-hand pinch.",
            expected=(
                "Maintain the last arm and finger targets for 1.1 seconds. "
                "The cube should remain stationary and above the required height."
            ),
        )
        start_time = float(obs["sim_time"])
        moved = robot.move_joints(command, duration=1.1)
        elapsed = float(moved["sim_time"]) - start_time
        obs, cube, samples = read_scene()
        actual_base = kin.position(obs["joint_pos"], BASE)
        clearance = float(cube[2] - radius - 0.010 - TABLE_Z)

        print(json.dumps({
            "phase": "hold",
            "interval": interval + 1,
            "elapsed_s": elapsed,
            "total_hold_s": float(obs["sim_time"]) - hold_start,
            "cube_median_m": cube.tolist(),
            "conservative_cube_clearance_m": clearance,
            "hand_drift_m": (actual_base - hold_base).tolist(),
            "cube_drift_m": (cube - hold_cube).tolist(),
        }))

        require(elapsed >= 1.05, "The hold was interrupted.")
        require(
            clearance >= 0.100
            and np.linalg.norm(actual_base - hold_base) <= 0.008
            and np.linalg.norm(cube - hold_cube) <= 0.012
            and np.linalg.norm(
                (cube - hold_cube) - (actual_base - hold_base)
            ) <= 0.012,
            "The cube's required height or stable hold could not be verified.",
        )

    require(
        float(obs["sim_time"]) - hold_start >= 2.0,
        "The verified hold lasted less than two seconds.",
    )
    print("TASK_COMPLETE")

except StopMotion as exc:
    print("TASK_FAILED: " + str(exc))
```