"""Pure helpers of test1-arms-isaaclab/controller/run_episode.py: which code runs and what the model is shown.

The published prompts and responses are replayed through these in test_run_structure.py; these are the edge cases.
"""
from __future__ import annotations

from _repo import module

ep = module("run_episode")


def test_extract_code_takes_the_last_python_block():
    text = "Plan.\n```python\nprint(1)\n```\nThen\n```py\nprint(2)\n```\n"
    assert ep.extract_code(text) == "print(2)"


def test_extract_code_ignores_other_fences_and_falls_back_to_a_tool_parameter():
    assert ep.extract_code("```json\n{}\n```") is None
    assert ep.extract_code("no code here") is None
    assert ep.extract_code('<parameter name="code">\nrobot.observe()\n</parameter>') == "robot.observe()"
    assert ep.extract_code('```python\na = 1\n```\n<parameter name="code">b = 2</parameter>') == "a = 1"


def obs():
    return {"sim_time": 1.5, "perceived_objects": {"orange_cube": {"position": [0.1, 0.2, 1.06]}}, "bodies": {"pelvis": [0, 0, 1]},
            "hand_quat_xyzw": {}, "joint_pos": {"left_hip_pitch_joint": 0.1, "right_knee_joint": 0.2, "left_ankle_roll_joint": 0.0,
                                                "waist_yaw_joint": 0.3, "right_elbow_joint": 0.4},
            "right_hand_touch_N": {"thumb": 1.0}, "arm_tracking_error_max_rad": 0.01}


def test_compact_obs_drops_legs_and_extra_fields():
    c = ep.compact_obs(obs())
    assert c["joint_pos"] == {"waist_yaw_joint": 0.3, "right_elbow_joint": 0.4}
    assert set(c) == {"sim_time", "perceived_objects", "bodies", "hand_quat_xyzw", "joint_pos"}
    assert ep.compact_obs(c) == c


def test_build_prompt_keeps_the_last_six_turns():
    steps = [{"n": i, "code": f"print({i})", "output": f"out {i}"} for i in range(1, 9)]
    p = ep.build_prompt("Lift the cube.", steps, obs(), 20)
    assert p.startswith("# Task\n\nLift the cube.\n")
    assert "This is turn 9 of at most 20." in p
    assert "(Turns 1-2 are omitted; their effects are in the observation.)" in p
    assert "## Turn 2\n" not in p and "## Turn 3\n" in p and "## Turn 8\n" in p
    assert p.rstrip().endswith("```")
    first = ep.build_prompt("Lift the cube.", [], obs(), 20)
    assert "# Your earlier turns" not in first and "This is turn 1 of at most 20." in first


def test_build_prompt_shows_only_the_tail_of_long_output():
    steps = [{"n": 1, "code": "x", "output": "A" * 5000 + "TAIL"}]
    p = ep.build_prompt("t", steps, obs(), 5)
    assert "A" * 2996 + "TAIL" in p and "A" * 2997 not in p        # the last 3000 characters
