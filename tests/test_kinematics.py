"""test1-arms-isaaclab/controller/kin.py: numpy FK and IK from model/h2plus_kinematics.json.

Besides round trips and joint limits, FK is checked against the simulator itself: every run_episode.py prompt.md
shows the joint angles and the link positions the simulator reported at the same moment (76 observations).
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from _repo import RUN_DIRS1, TEST1, is_continuous, load_run, module, observation_from_prompt, step_dir

kin_mod = module("kin")
sdk = module("robot_sdk1")
ARM = sdk.ARM_JOINTS["right"]
HAND = "right_hand_C_MC"
PINCH = sdk.PALM_POINT["right"]


@pytest.fixture
def kin():
    return kin_mod.Kinematics()          # fresh: set_base() changes the instance


def logged_observations():
    out = []
    for d in RUN_DIRS1:
        if is_continuous(load_run(d)):
            continue
        for s in load_run(d)["steps"]:
            out.append((f"{d.name}/step-{s['n']:02d}", observation_from_prompt((step_dir(d, s["n"]) / "prompt.md").read_text())))
    return out


OBSERVATIONS = logged_observations()


def test_model_file():
    data = json.loads(kin_mod.MODEL.read_text())
    assert data["transform_layout"] == "p(x,y,z) + quat(x,y,z,w)"
    k = kin_mod.Kinematics()
    assert len(k.limits) == 75
    assert all(lo < hi for lo, hi in k.limits.values())
    assert k.chain_joints(HAND) == sdk.WAIST_JOINTS + ARM
    for finger, names in sdk.HAND_JOINTS["right"].items():
        assert k.chain_joints(f"right_{finger}_DP") == sdk.WAIST_JOINTS + ARM + names, finger


def test_fk_matches_the_simulator_in_every_logged_observation(kin):
    """test1 README: kin.py 'matches the robot to within 0.1 mm'. The logs round joint angles to 1e-4 rad and
    positions to 0.1 mm, which alone allows about 0.1 mm more, so the bound checked here is 0.15 mm."""
    assert len(OBSERVATIONS) == 76
    worst = 0.0
    for where, obs in OBSERVATIONS:
        for body, pos in obs["bodies"].items():
            err = float(np.linalg.norm(kin.position(obs["joint_pos"], body) - np.array(pos)))
            assert err < 0.15e-3, (where, body, err)
            worst = max(worst, err)
    assert worst > 0          # the comparison really ran


def test_fk_hand_orientation_matches_the_simulator(kin):
    """Same check for the logged hand quaternions (normalised: they are stored rounded to 4 decimals)."""
    n = 0
    for where, obs in OBSERVATIONS:
        for body, q in (obs.get("hand_quat_xyzw") or {}).items():
            q = np.array(q) / np.linalg.norm(q)
            R_log = kin_mod._quat_to_R(q)
            R_fk = kin.fk(obs["joint_pos"], body)[:3, :3]
            angle = np.degrees(np.linalg.norm(rotation_vector(R_log.T @ R_fk)))
            assert angle < 0.05, (where, body, angle)
            n += 1
    assert n == 152


def rotation_vector(R):
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    return w if s < 1e-12 else w / s * np.arctan2(s, c)


def test_fk_gives_proper_rigid_transforms(kin):
    rng = np.random.default_rng(3)
    q = {n: float(rng.uniform(lo, hi)) for n, (lo, hi) in kin.limits.items()}
    for link in (HAND, "right_index_DP", "left_thumb_DP", "head_pitch_link", "pelvis"):
        T = kin.fk(q, link)
        assert np.allclose(T[3], [0, 0, 0, 1])
        # the model's quaternions were exported as float32 and are not re-normalised, hence 1e-6 and not 1e-12
        assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=5e-6)
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=5e-6)
    # an offset is a point in the link frame
    off = (0.01, -0.02, 0.03)
    T = kin.fk(q, HAND)
    assert np.allclose(kin.position(q, HAND, off), (T @ np.array([*off, 1.0]))[:3])


def test_unknown_joints_count_as_zero_and_the_base_can_move(kin):
    q0 = {}
    p0 = kin.position(q0, HAND)
    assert np.allclose(p0, kin.position({"not_a_joint": 1.0}, HAND))
    pelvis = [float(v) for v in kin.by_child["pelvis"]["X_p"]]
    kin.set_base([pelvis[0] + 0.5, pelvis[1] - 0.25, pelvis[2], *pelvis[3:]])
    assert np.allclose(kin.position(q0, HAND), p0 + [0.5, -0.25, 0.0])


def random_arm_pose(kin, rng, margin=0.2):
    return {n: float(rng.uniform(kin.limits[n][0] + margin, kin.limits[n][1] - margin)) for n in ARM}


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_ik_round_trip(kin, seed):
    """FK of a random arm pose gives a target; IK from a nearby start finds a pose that reaches it."""
    rng = np.random.default_rng(seed)
    q_true = random_arm_pose(kin, rng)
    target = kin.position(q_true, HAND, PINCH)
    q0 = {n: float(np.clip(v + rng.normal(0, 0.2), kin.limits[n][0] + 0.05, kin.limits[n][1] - 0.05)) for n, v in q_true.items()}
    q, err = kin.ik_position(q0, HAND, target, ARM, offset=PINCH, posture_weight=0.0)
    reached = kin.position(q, HAND, PINCH)
    assert err == pytest.approx(float(np.linalg.norm(target - reached)), abs=1e-12)
    assert err < 0.002                                  # the default tolerance
    assert set(q) == set(ARM)


def test_ik_at_the_target_returns_the_start(kin):
    rng = np.random.default_rng(7)
    q_true = random_arm_pose(kin, rng)
    q, err = kin.ik_position(q_true, HAND, kin.position(q_true, HAND, PINCH), ARM, offset=PINCH)
    assert err < 1e-12 and q == q_true


def test_ik_keeps_joints_inside_limits_minus_margin(kin):
    """An unreachable target: IK stretches toward it but never leaves [lower + margin, upper - margin]."""
    q0 = {n: 0.0 for n in ARM}
    target = np.array([3.0, -2.0, 1.0])
    for margin in (0.03, 0.2):
        q, err = kin.ik_position(q0, HAND, target, ARM, margin=margin, iters=60)
        for n in ARM:
            lo, hi = kin.limits[n]
            assert lo + margin - 1e-12 <= q[n] <= hi - margin + 1e-12, (n, q[n], margin)
        assert err == pytest.approx(float(np.linalg.norm(target - kin.position(q, HAND))), abs=1e-12)
        assert err > 2.5                                 # far out of reach (the arm is under 1 m long)
    # the result names only the joints IK may move; the others stay as the caller has them
    q, _ = kin.ik_position(dict(q0, waist_yaw_joint=0.3), HAND, target, ARM, iters=5)
    assert set(q) == set(ARM)


def test_ik_steps_are_clipped_per_iteration(kin):
    """One iteration moves each joint by at most 0.15 rad."""
    q0 = {n: float(np.clip(0.0, kin.limits[n][0] + 0.03, kin.limits[n][1] - 0.03)) for n in ARM}
    q, _ = kin.ik_position(q0, HAND, [3.0, -2.0, 1.0], ARM, iters=1)
    assert max(abs(q[n] - q0[n]) for n in ARM) <= 0.15 + 1e-12


# ---- robot_sdk.py hand geometry (pure FK on top of kin) ---------------------------------------------------------

NVIDIA_PINCH = {  # prompts/system.md: NVIDIA's scripted thumb-index pinch for the right hand
    "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03, "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55,
    "right_index_DIP": 0.03}


def pads(kin, q):
    return (kin.position(q, "right_thumb_DP", sdk.PAD_POINT["thumb"]), kin.position(q, "right_index_DP", sdk.PAD_POINT["index"]))


def test_hand_point_is_fk_of_the_palm_point():
    obs = OBSERVATIONS[0][1]
    for side in ("left", "right"):
        want = sdk.kin.position(obs["joint_pos"], f"{side}_hand_C_MC", sdk.PALM_POINT[side])
        assert np.allclose(sdk.hand_point(obs, side), want)


def test_nvidia_pinch_midpoint_is_at_the_measured_pinch_point(kin):
    """robot_sdk.py: in NVIDIA's pinch pose the pads' midpoint is '0.5 mm from NVIDIA's measured pinch point'."""
    thumb, index = pads(kin, NVIDIA_PINCH)
    mid = (thumb + index) / 2
    assert np.linalg.norm(mid - kin.position(NVIDIA_PINCH, HAND, PINCH)) * 1000 == pytest.approx(0.5, abs=0.05)


@pytest.mark.xfail(strict=True, reason="robot_sdk.py comment above PAD_POINT says NVIDIA's pinch pose puts the "
                   "thumb and index pads 1.9 mm apart; FK with PAD_POINT and the pose from prompts/system.md gives 3.7 mm")
def test_nvidia_pinch_pad_gap(kin):
    thumb, index = pads(kin, NVIDIA_PINCH)
    assert np.linalg.norm(thumb - index) * 1000 == pytest.approx(1.9, abs=0.1)


def test_palm_frame_and_finger_pads_are_consistent():
    obs = OBSERVATIONS[0][1]
    pf = sdk.palm_frame(obs)
    for a in ("normal", "fingers", "across"):
        assert np.linalg.norm(pf[a]) == pytest.approx(1.0)
    assert np.cross(pf["normal"], pf["across"]) @ pf["fingers"] == pytest.approx(1.0)
    fp = sdk.finger_pads(obs)
    assert set(fp) == set(sdk.FINGERS)
    assert np.allclose(fp["thumb"], pads(sdk.kin, obs["joint_pos"])[0])
    assert np.linalg.norm(sdk.pad_normal(obs, "index")) == pytest.approx(1.0)


def test_kinematics_file_matches_controller_path():
    assert kin_mod.MODEL == TEST1 / "controller" / "model" / "h2plus_kinematics.json"
