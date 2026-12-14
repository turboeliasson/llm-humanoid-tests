# Can a general LLM drive a humanoid robot just by writing Python?

![A simulated humanoid picks an orange cube off a table, walks to a bin and drops it in](docs/media/astra63-carry-medium.gif)

*GPT-6.3 Astra at medium effort on the carry task in test 2. MuJoCo replay at 4x speed. This run passes the
original referee. It fails the stricter verdict described below, because a finger touched a wall of the bin for 0.48 s.*

Two small simulation tests from November 2026 and a December rerun with GPT-6.3 Astra, with the prompts, the
harness code and the full run logs.
I'm not a robotics engineer. I run a short-term rental business and got curious, so I built the test rigs
with AI coding agents. The rigs may have mistakes. Everything here is simulation only.

Robot: Unitree H2 Plus with two Sharpa Wave hands, 75 actuated joints.

The model gets one tool: run a Python program on the robot and read what it printed. Physics is frozen while
it thinks. It cannot touch the simulator, rehearse a motion or rewind. A separate referee script reads the
simulator state and decides pass or fail. The model saying "task complete" does not count.

In test 2 the model's programs run as a separate locked-down user and the simulator's control socket is
root-only. In test 1 it is only a rule in the prompt. In the two harness setups of test 2 MuJoCo is installed for
the harness's own kinematics, so a program could have loaded the robot model and rehearsed there. No published
program did any of this.

- Read every run in the [log browser](https://turboeliasson.github.io/llm-humanoid-tests/): each program the
  model wrote, what it printed, the camera frames and the referee's numbers.
- How the tests work and where they are weak: [docs/methodology.md](docs/methodology.md).
- Try test 2 on your own laptop, no GPU or cloud machine needed: [docs/quickstart-local.md](docs/quickstart-local.md).

## Test 1: arms and hands only, pelvis fixed (`test1-arms-isaaclab/`)

Isaac Lab 3 with the Newton (MuJoCo Warp) backend at 400 Hz. Task: pick up a 5 cm cube, lift it 10 cm and hold
it for 2 seconds. The model gets joint position commands, FK and IK from the kinematic model, and a noisy cube
position instead of a camera. The prompt has the finger angles from NVIDIA's scripted pinch demo, and the second
prompt version adds lessons from earlier failed attempts, so this is not a cold start.

- Claude Opus 5.5 passed 3 of 3. The fastest run took 21.6 minutes for 23 seconds of robot motion
  (19 programs, 14 minutes of thinking).
- GPT-6 Astra failed twice, then passed in 41 minutes on the second prompt version.
- Gemini 4 Argon passed once in 95 minutes, then ran out of calls on the second prompt version.
- Taking a duvet out of its cover failed completely. In four attempts the cover never covered less than 93% of
  the duvet. In the longest one (70 minutes) the lowest it got was 97%, and it was back at 100% at the end.
  The fourth attempt started on the same simulator while the third was still running, so for 8 minutes both sent
  programs to one robot. The last 3 turns of the third and the first 4 of the fourth are not clean.

Prompts: `prompts/system.md` (v1), `system_v2.md` (v2 with lessons), `system_v3_fullhand.md`, `system_v4_bed.md`
(duvet). Note the benchmark caveat at the bottom of `test1-arms-isaaclab/README.md`: three v1 runs had the SDK
changed under them, so their timing numbers are inflated.

## Test 2: free-standing robot (`test2-freestanding-mujoco/`)

MuJoCo. Three tasks: pick the cube, walk 1 m to the table, and carry the cube to a bin 1.3 m to the left.
Three setups:

- **Bare** (`prompts/bare.md`, `sdk/`): raw motor commands (position, gains, torque), IMU, foot force sensors,
  fingertip touch and a head RGB-D camera. No balance controller, no IK, no vision code, nothing trained.
  The bare SDK also has `robot.locomotion()`, which switches on the trained walking policy that Harness 2 uses. No
  bare run called it, and the robot now refuses it in the bare and Harness 1 setups.
- **Harness 1** (`prompts/harness.md`, `harness/`): hand-written balance, slow stepping, IK and a cube finder.
  Nothing trained.
- **Harness 2** (`prompts/harness2.md`, `harness2/`): a PPO walking policy for the legs (trained in mjlab,
  `plant/walk/policy.onnx`) plus hand-written skills such as walk_to, pick and place_in_box.

One run per cell, except Harness 2 pick, which has two. There is also an earlier Harness 2 carry run
(`h2-carry-fable-1`) with no verdict: I stopped it at call 25 to fix the harness (reach path, open hand) and
started again. The carry result in the table is from the fixed harness. Times are wall-clock including thinking. A reset means the model asked for the robot to be
stood back up at the start.

| Setup | Model | Pick | Walk 1 m | Carry to bin |
|---|---|---|---|---|
| Bare | Opus 5.5 | pass, 16.9 min, 2 resets | pass, 48.8 min, 1 fall, 22 resets | pass, 54.5 min, 2 falls, 19 resets |
| Harness 1 | Opus 5.5 | pass, 2.2 min | pass, 12.7 min, 3 falls, 3 resets | fail, 33 min, 10 falls, 13 resets |
| Harness 2 | Fable 5.2 | pass, 0.7 and 1.0 min | fail, 10.6 min, stopped about 15 cm short | pass, 11.2 min, 1 reset |

In the bare runs Opus wrote its own forward kinematics, centre-of-mass estimate, leg IK and an ankle-feedback
balance controller. It tried a LIPM-style dynamic gait first, dropped it, and ended up with slow quasi-static
steps. In the bare carry run it ended up passing the cube to its left hand and throwing it into the bin from
where it stood. The referee only checks that the cube is in the bin and the robot is standing, so that passed.

### A second, stricter verdict

The referee above is simple on purpose, and the thrown cube shows what that lets through. The referee now also
gives a stricter verdict next to the original one. It only asks for what the task text or the prompt asks for. In
pick the right hand must be holding the cube during the 2 seconds. In walk the robot must stand still for the
3 seconds. In carry the hand must let go of the cube over the bin. In Harness 2 the hand must never touch the
furniture, because its prompt says so. The original verdict is unchanged, and the tables on this page show the
original verdict unless they say otherwise.

I re-scored the 13 published passes as far as their logs allow: 2 pass the stricter verdict, 5 fail it and 6 cannot
be decided. The bare carry fails because the cube was thrown. The Harness 2 carry by Fable fails because the hand
was on the furniture for 11.1 s. Three of the five Astra carries below fail for the same reason and two pass. The
four pick passes and the two walk passes cannot be decided, because those runs did not record what the rules need.
New runs record it. The two passes and the thrown cube rest on positions the programs printed, not on the
simulator's ground truth. Rules, thresholds and the full table are in [docs/strict-referee.md](docs/strict-referee.md).

### GPT-6.3 Astra at seven effort levels (December)

On 11 December I reran the Harness 2 carry task with GPT-6.3 Astra through Codex, once at each reasoning-effort
level. Same prompt file for every run.

| Effort | Outcome | Stricter verdict | Wall time | Thinking | Robot time | Programs |
|---|---|---|---|---|---|---|
| low | pass | pass | 3.4 min | 0.9 min | 103 s | 14 |
| medium | pass | fail, hand on furniture 0.48 s | 1.8 min | 0.5 min | 54 s | 6 |
| high | pass | fail, hand on furniture 6.88 s | 3.6 min | 1.2 min | 108 s | 15 |
| xhigh | pass | fail, hand on furniture 2.72 s | 4.9 min | 2.5 min | 94 s | 18 |
| max | pass | pass | 3.5 min | 1.7 min | 73 s | 10 |
| ultra | did not complete | | | | | |
| persistent | did not complete | | | | | |

Ultra and persistent were interrupted while the model was still working, so they have no result. They are not
passes and not fails. One run per level, so the differences between levels may be noise. Thinking is the time
between programs, so it includes the CLI's overhead and network time. The Fable 5.2 run on the
same task in the table above took 11.2 minutes, but it ran four weeks earlier through a different CLI and got the
system prompt in a different way. The full table, the prompt check and the caveats are in
[docs/astra-6.3-effort-sweep.md](docs/astra-6.3-effort-sweep.md).

## Run logs

Every run is in `runs/<run id>/`.

- Test 1: `run.json` (task, model, outcome, timing) and per turn `step-NN/code.py` and `output.txt`, plus
  `events.jsonl` (every move and judgment the program made) for turns that moved the robot, asked Jev or logged
  anything. The 7 runs from the
  first two rounds also have `prompt.md` and `response.md` per turn. The 8 later runs (`-h1`, `fullhand-1`,
  `cover-off-1` to `4`) used one continuous session whose transcript is not in the repo, so for those you get
  the programs and their output but not the model's messages. One run has a `debrief.md`. Two Gemini turns
  where the CLI hung have only `prompt.md`.
- Test 2: `run.json`, `agent_transcript.jsonl` (the Claude Code or Codex session as JSON lines, without the
  model's private reasoning), and per program `step-NNN/code.py`, `output.txt` and any camera frames the model
  asked for. The two interrupted Astra runs end with a call that never returned. That last step has only
  `code.py`, and the `NOTE.md` in each folder explains it.

The run ids say what they are, for example `20261115-201514-bare-carry-opus-1`.

## Running it yourself

The quickest way in is test 2 with a hand-written program instead of a model. It runs on one laptop, CPU only,
and gives you a referee verdict in a few minutes: [docs/quickstart-local.md](docs/quickstart-local.md). I have
tested it on macOS on Apple silicon, and CI runs its stand and pick checks on Linux (Ubuntu 24.04) on every change.
In local mode the robot programs run as your own user,
so read the warning there before letting a model drive it.

Every new test 2 run records what it was made with: the commit, SHA-256 of the prompt, harness, plant and model
files, the library versions and the noise seed (`--seed`, default 0 as in all published runs).
`python3 tools/verify_run.py <run folder>` checks a run against your checkout. The published runs predate this and
have no such record. A run repeats exactly on the same machine. Between my Mac and the Linux CI machines the
verdicts, robot times, falls and lift holds matched, but the trajectories differ from the first tick, enough in
the pick to change the fourth decimal of the pelvis end position, so do not expect bit-identical logs from
another CPU.

For the full setup you need a Linux GPU machine for the simulator (I used RunPod: an RTX 4090 for test 1, any CPU
box works for the MuJoCo plant in test 2) and something that can call the models.

- Test 1: `pod/setup.sh` installs a pinned Isaac Lab, which loads the H2 Plus + Sharpa USD that NVIDIA's Isaac
  Lab demo uses. `controller/model/` has the URDF, the hand meshes and `h2plus_kinematics.json` (exported once from
  that asset) for `controller/kin.py`. `ref/` has the NVIDIA demo scripts the simulator setup was based on.
  The `offload` commands in `test1-arms-isaaclab/README.md` are a small private RunPod helper; plain SSH works.
- Test 2: `plant/h2_build.py` builds the MuJoCo model from the files in `vendor/`: the H2 body from Unitree's
  `unitree_rl_mjlab`, the Wave hands from `sharpa-urdf-usd-xml` and the H2 Plus URDF from `unitree_ros` (for the
  hand mount). `plant/export_model.py` writes `model/kinematics.json` and `model/standing_qpos.npy`, which are
  included. The compiled `.mjb` scenes (about 100 MB each) are not; the build script makes them.
  `pod/setup.sh` and `pod/install.sh` set up the plant and the locked-down user the AI's code runs as.
- Models: Claude runs through `claude -p` (Claude Code), Astra through Codex, Gemini through Vertex AI
  (set `GCP_PROJECT`). In test 2 Claude Code and Codex are adapters in
  `test2-freestanding-mujoco/controller/adapters/` (Gemini ran only in test 1), and
  [docs/adding-a-model.md](docs/adding-a-model.md) explains how to add another. A third adapter is for models
  you host yourself: anything that serves the OpenAI chat completions protocol with tool calls
  (`--model openai-compat:<name>`). I have only tested it against a scripted fake server, not a real model. `jev.ask()` calls Jev, a fast
  typed-judgment model, through the TypeSafe API (set `TYPESAFE_API_KEY`). A model can do without it, but in
  test 1 the SDK also calls it by default on every move of 0.3 s or longer.

## Third-party files

The robot model files belong to their makers and keep their own licenses. They are included unmodified for
non-commercial research and reproducibility:

- `test2-freestanding-mujoco/vendor/unitree_rl_mjlab/`: Unitree Robotics, Apache 2.0 (`LICENCE`),
  from https://github.com/unitreerobotics/unitree_rl_mjlab (commit 1425b15)
- `test2-freestanding-mujoco/vendor/sharpa-urdf-usd-xml/`: Sharpa Group, Apache 2.0 (`LICENSE.txt`),
  from https://github.com/sharpa-robotics/sharpa-urdf-usd-xml (commit d323b37)
- `test2-freestanding-mujoco/vendor/unitree_ros/`: Unitree Robotics, BSD 3-Clause (`LICENSE`),
  from https://github.com/unitreerobotics/unitree_ros (commit 157ff95)
- `test1-arms-isaaclab/controller/model/`: H2 Plus with Sharpa hands URDF and Sharpa meshes, from the same
  Unitree and Sharpa sources
- `test1-arms-isaaclab/ref/`: scripts from NVIDIA's Isaac Lab H2 + Sharpa demo, under Isaac Lab's license
  (https://github.com/isaac-sim/IsaacLab)

If you own any of these files and want them removed, open an issue.

## Caveats

- Opus and Fable never ran in the same setup in test 2, so that table is not a model comparison.
- Nothing carries over between runs unless I paste lessons into the prompt. It does not get faster with practice.
- The pass/fail referee is simple on purpose. Read the logs before trusting a pass.

If you have ideas for making this a fairer test, or know what would break first on real hardware, open an issue.

## More detail and contributing

- [docs/methodology.md](docs/methodology.md): what the model gets in each setup, what the referee checks with the
  exact thresholds, how falls, resets and times are counted, and the known weaknesses.
- [docs/run-format.md](docs/run-format.md): what is in a run folder, and how to recompute every number on this
  page from the logs.
- [docs/architecture.md](docs/architecture.md): how the controller, the robot tool, the simulator and the referee
  fit together.
- [docs/strict-referee.md](docs/strict-referee.md): the stricter verdict, its rules and the published runs
  re-scored with it.
- [docs/open-questions.md](docs/open-questions.md): what I think should be fixed or tested next.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to add a run with another model, propose a task or report a flaw.
  [SECURITY.md](SECURITY.md) covers the risk of running model-written code.

The numbers on this page are checked against the run logs by the tests in `tests/` on every change. Corrections
to earlier versions of this page are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT for my code, prompts and logs (see `LICENSE`). Third-party files keep their own licenses (see above).
