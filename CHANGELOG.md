# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Changes to prompts, the SDK, the harnesses, the plants or the referees change what a run measures. Entries for them
say which published runs they would have affected.

## [Unreleased]

## [0.3.0] - 2026-12-14

Two changes alter what a future test 2 run is allowed to do or records: the bare and Harness 1 setups now match their
prompts (#20), and the referee gives a second, stricter verdict (#24). Neither would have changed a published run. No
published bare or Harness 1 program called `robot.locomotion()`, the longest published bare program used 49.84 s of
robot time, and the original verdict is unchanged, so every stored verdict still replays (`tests/test_referee.py`).
Prompts, harnesses and test 1 did not change.

### Added

- A second, stricter verdict next to the original one, stored as `referee.strict` for pick, walk and carry (#24). It
  asks only for what the task text or the setup's prompt asks for: in pick the right hand holds the cube for the
  2 seconds, in walk the robot stands still for the 3 seconds (pelvis slower than 0.05 m/s, each sole carrying at least
  73 N, inside the target area), in carry the hand lets go of the cube over the bin's footprint, and in Harness 2 no
  hand touches the furniture, because its prompt says so. A strict pass is always also an original pass, and a rule
  whose measurement is missing gives "cannot be decided" instead of a guess. The plant records what the rules need on
  every tick (`Plant.strict_tick` in `plant/server.py`), and `controller/run.py` and `controller/run_scripted.py` pass
  the setup to the referee. `docs/strict-referee.md` has the rules and where each threshold comes from, the log
  browser shows the strict verdict where a run has one, and `tests/test_strict_referee.py` tests the rules and pins the
  re-score of the published runs. This changes what a future run records: its referee block gets the `strict` entry,
  and the per-step plant counters get `max_hand_hold_s` and `max_pinch_hold_s`. `strict_tick` only reads the
  simulation state, so the physics and the original verdict are the same as before.
- A third model adapter for test 2, `controller/adapters/openai_compat.py`, for models you host yourself behind any
  server that speaks the OpenAI chat completions protocol with tool calls (`--model openai-compat:<name>`) (#21). It
  runs the tool loop itself, offers the same `run_robot_code` tool (its name, description and arguments now live in
  `controller/core.py`, unchanged), refuses to send a key over plain http to another machine and keeps the key out of
  every file it writes. It has only been tested against a scripted fake server, not a real model. No published run
  used it.
- Run provenance (#23). `run.py` and `run_scripted.py` write a `provenance` block into every new test 2 `run.json`:
  the git commit and whether the tree had changes, SHA-256 of the prompt, the SDK and harness, the referee, the plant
  code and the model files, the Python, MuJoCo, NumPy and onnxruntime versions on the plant side, the adapter and agent
  CLI version, the call and time limits, whether the walking policy was allowed, and the noise seed. Every model run
  also saves the first message exactly as sent, as `prompt.txt`. `tools/verify_run.py <run folder>` compares a run with
  a checkout, hash by hash. The published runs were made before this and have no such record; `verify_run.py` reports
  them as "no provenance recorded", which is not a failure.
- `--seed` on `run.py` and `run_scripted.py` (#23): the seed of the plant's sensor noise (the odometry noise programs
  see). The default is 0, the fixed seed every published run had, and with it nothing changes. Another seed changes
  that noise and nothing else.
- A `local-runner` CI job (#22). On every change it runs the local quickstart on Ubuntu 24.04: it installs with
  `pip install ".[ai]"`, builds the model from `vendor/` and checks it against the committed files, runs the stand check
  twice on the runner and once more in a slim Debian container and fails unless the three runs agree exactly, and runs
  the pick check with the head camera rendered through EGL.

### Changed

- The bare and Harness 1 setups now match their prompts (#20). The plant refuses `robot.locomotion()` in both, so only
  Harness 2 can switch on the trained walking policy; the program gets a `RobotError` and nothing in that step is
  applied. Bare programs get 180 s of robot time, as `prompts/bare.md` has always said; until now the plant gave every
  setup 300 s. Harness 1 and Harness 2 keep 300 s. The limits live in `plant/setups.py`, the plant learns them over the
  operator socket before each program, and `tests/test_setups.py` fails if a prompt and the code disagree. This changes
  what a future bare or Harness 1 program may do. It would not have changed a published run: no published bare or
  Harness 1 program called `locomotion()`, and the longest published bare program used 49.84 s of robot time
  (`20261115-201514-bare-carry-opus-1`, step 47). No prompt changed. The SDK's docstring for `robot.locomotion()` now
  says that a robot without a walking controller refuses it.
- The docs were brought in line with the changes above. Every code link in `docs/`, `CONTRIBUTING.md` and
  `SECURITY.md` now carries the text it points at, and `tools/doc_links.py` checks on every change that the text is
  still there. Statements about how the published runs were made link to the 0.1.0 commit, and statements about the
  current code link to main. This affects no published run.
- `plant/localplant.py` reads `/proc` on Linux to see whether the plant is running, because slim containers have no
  `ps` (#22). Before, the runner crashed after the episode there and left the plant running. macOS still uses `ps`.

### Findings

What this round learned about the published results.

- The stricter verdict, applied to the 13 published test 2 passes as far as their logs allow
  (`docs/strict-referee.md`): 2 pass it (Astra low and max), 5 fail it and 6 cannot be decided. The bare carry fails
  because the robot threw the cube: its own log has the hand opening at y = 0.849 m, moving at 2.3 m/s, and the bin's
  footprint starts at y = 1.10 m. The Fable Harness 2 carry fails on 11.1 s of hand contact with the furniture, and the
  Astra medium, high and xhigh carries on 0.48, 6.88 and 2.72 s. The four pick passes and the two walk passes cannot be
  decided, because those runs did not record per-tick contacts or pelvis speed. The two passes and the thrown cube come
  from what the programs printed (the harness's own release estimate, the bare program's own kinematics), not from the
  simulator's ground truth.
- Until #20 the published bare runs were allowed 300 s of robot time per program while their prompt said 180 s, and
  the trained walking policy was reachable in the bare and Harness 1 setups. Neither was used.
- The local simulation repeats exactly on one machine, and CI checks that for the stand check. Between a Mac (Apple
  silicon) and the Linux CI machines (x86-64) the verdicts, robot times, falls and lift holds matched, but the
  trajectories differ from the first 20 ms tick: by less than 1e-7 in the stand check, and in the pick check by up to
  0.03 rad in one finger joint and 0.05 mm at the pelvis, enough to change the fourth decimal of the pelvis end
  position on CI machines with AVX-512. A plain MuJoCo rollout already differs between the Mac and Linux, and NumPy's
  linear algebra differs between x86 CPUs with and without AVX-512 (`docs/quickstart-local.md`).

## [0.2.0] - 2026-12-14

None of the changes below changes what a published run measured. The referee decides exactly as before
(`tests/test_referee.py` replays the stored verdict of every run), and the plant changes only move where its sockets
and the model files are found.

### Added

- Local runner for test 2. With the pod name `local`, `plant/localplant.py` runs the plant on this machine with no
  SSH, and `controller/run_scripted.py` sends hand-written robot programs through the same tool path and referee as a
  model's programs, with no model involved. `plant/export_model.py` builds the MuJoCo model from the files in
  `vendor/` (`--mjb-only` writes just the two `.mjb` files). The steps are in `docs/quickstart-local.md`, and
  `pyproject.toml` lists the pinned dependencies.
- Tests and CI. JSON Schemas for the test 1 and test 2 `run.json` formats (`schemas/`) and a pytest suite
  (`tests/`). It checks every run folder against its `run.json` and transcript, recomputes the numbers in the README
  and in `docs/astra-6.3-effort-sweep.md` from the logs, replays the test 2 referee on every run with a verdict, tests
  the kinematics and other code that runs without a simulator, and scans the tracked files for home paths, keys,
  tokens and email addresses. GitHub Actions runs ruff, the tests, `tools/effort_sweep.py --check` and
  `tools/build_site.py --check` on every push and pull request.
- `test2-freestanding-mujoco/controller/referee.py`: the test 2 pass or fail decision as pure functions of the
  plant's ground truth. `controller/run.py` and the local runner both use it.
- Model adapters for test 2 in `controller/adapters/`: Claude Code (the session code that ran every Claude run,
  moved out of `run.py` unchanged) and Codex (ChatGPT plan login, checks the model and effort Codex really used).
  `run.py` picks the adapter from the model name, records an adapter error as `session_error` and still runs the
  referee, and runs the plant on this machine with `--pod local`. `docs/adding-a-model.md` explains how to add one.
- GPT-6.3 Astra effort sweep: seven test 2 carry runs in the Harness 2 setup from 11 December 2026, through Codex,
  one at each effort level. Five finished and passed. Ultra and persistent were interrupted and have no verdict; each
  of their folders has a `NOTE.md`. `tools/effort_sweep.py` makes the results table in
  `docs/astra-6.3-effort-sweep.md`, and `docs/media/` has replay animations of the finished runs.
- Log browser: `tools/build_site.py` builds a static site with every program, output, camera frame and referee result
  of both tests (`docs/log-browser.md`). GitHub Pages publishes it on every push to main.
- Docs: `docs/methodology.md`, `docs/run-format.md`, `docs/architecture.md`, `docs/open-questions.md`,
  `CONTRIBUTING.md`, `SECURITY.md`, issue forms, a pull request template and this changelog.

### Changed

- `controller/run.py` no longer holds the Claude Code session or the referee decision. They moved to
  `controller/adapters/claude_code.py` and `controller/referee.py` without changing what they do, and on a pod
  `run.py` behaves as before.
- `plant/server.py` and `plant/exec_code.py` read their socket folder from `ROBOT_RUN_DIR` so the local runner can use
  them. On a pod nothing changes.
- Three unused imports were removed (`controller/core.py`, `plant/server.py`, `plant/export_model.py`), and the line
  links in the docs were moved to where the code is now.

### Corrections

Statements in the 0.1.0 README that the run logs or the code did not support, and what the README says now.

- Test 1, fastest Opus run: it said "21.6 minutes for 29 seconds of robot motion". It now says 23 seconds. The
  programs moved the robot for 23.2 s. 29 s was the robot clock at the end, and that clock had not restarted after
  earlier use of the same simulator.
- Test 1, duvet: it said "After 70 minutes the cover still covered 97% of the duvet". It now says that in four
  attempts the cover never covered less than 93%, and that in the longest one (70 minutes) the lowest it got was 97%
  and it was back at 100% at the end. The README now also says that the third and fourth attempts ran on the same
  simulator for 8 minutes, so the last 3 turns of the third and the first 4 of the fourth are not clean.
- Test 2 table: the Harness 1 walk and carry cells left out the resets. They now say 3 resets and 13 resets.
- Test 2: it said "One run per cell". It now says that Harness 2 pick has two runs, and it names the earlier Harness 2
  carry run (`h2-carry-fable-1`) that was stopped at call 25 to fix the harness and has no verdict.
- Test 1 run logs: it listed `debrief.md` and, per turn, `prompt.md` and `response.md` for every run. Only one run
  has a `debrief.md`, and only the 7 runs from the first two rounds have `prompt.md` and `response.md`. The 8
  continuous-session runs have the programs and their output but not the model's messages. The README now says so.
- What the model can reach: it said the model "cannot touch the simulator, rehearse a motion or rewind" with no
  qualification. In test 1 that is only a rule in the prompt, and in the two harness setups of test 2 MuJoCo is
  installed for the harness, so a program could have loaded the robot model. The README now says so, and that no
  published program did.
- Bare setup: it said the bare setup has nothing trained, but the bare SDK still has `robot.locomotion()`, which
  switches on the trained walking policy. The README now says so. The bare prompt does not mention it and no bare run
  called it.
- Jev: it said Jev "is optional". It now says a model can do without it, but in test 1 the SDK calls it by default on
  every move of 0.3 s or longer.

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
