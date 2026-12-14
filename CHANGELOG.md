# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Changes to prompts, the SDK, the harnesses, the plants or the referees change what a run measures. Entries for them
say which published runs they would have affected.

## [Unreleased]

## [0.1.0] - 2026-12-05

First public release: the prompts, harness code and full run logs of two simulation tests.

### Added

- Test 1, arms and hands with the pelvis fixed, in Isaac Lab 3 with the Newton MuJoCo Warp backend
  (`test1-arms-isaaclab/`): the lockstep plant with the cube and duvet scenes (`sim/`), the turn-based and continuous
  controllers, the robot SDK with the Jev watchdog, numpy kinematics, the dashboard, replay, bench and debrief tools
  (`controller/`), the pod setup scripts (`pod/`), the four system prompts (`prompts/`) and the NVIDIA Isaac Lab demo
  scripts the plant was based on (`ref/`).
- Test 1 run logs from 3 November 2026: 15 run folders (cube pick with Claude Opus 5.5, GPT-6 Astra and Gemini 4
  Argon on prompts v1 and v2, one whole-hand pick, four duvet cover attempts) and the bench logs.
- Test 2, a free-standing robot in MuJoCo (`test2-freestanding-mujoco/`): the plant with its robot and operator
  sockets and the program executor (`plant/`), the trained walking policy (`plant/walk/`), the bare SDK (`sdk/`),
  Harness 1 (`harness/`) and Harness 2 (`harness2/`), the controller with the MCP tool and the Jev proxy
  (`controller/`), the pod scripts that set up the restricted `ai` user (`pod/`), developer scripts (`tests/`) and the
  prompts for the three setups.
- Test 2 run logs from 15 November 2026: 11 run folders (Claude Opus 5.5 in the bare and Harness 1 setups, Claude
  Fable 5.2 in Harness 2; pick, walk and carry).
- Robot model files, unmodified, with their licenses: Unitree's `unitree_rl_mjlab` H2 model, Sharpa's Wave hands and
  Unitree's H2 Plus URDF under `test2-freestanding-mujoco/vendor/`, and the test 1 URDF and hand meshes under
  `test1-arms-isaaclab/controller/model/`. The exported `kinematics.json` and `standing_qpos.npy` for test 2. The
  compiled `.mjb` scenes are not included.
- README with the results and caveats, and the MIT license.
