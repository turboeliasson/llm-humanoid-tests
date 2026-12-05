# Can a general LLM drive a humanoid robot just by writing Python?

Two small simulation tests from November 2026, with the prompts, the harness code and the full run logs.
I'm not a robotics engineer. I run a short-term rental business and got curious, so I built the test rigs
with AI coding agents. The rigs may have mistakes. Everything here is simulation only.

Robot: Unitree H2 Plus with two Sharpa Wave hands, 75 actuated joints.

The model gets one tool: run a Python program on the robot and read what it printed. Physics is frozen while
it thinks. It cannot touch the simulator, rehearse a motion or rewind. A separate referee script reads the
simulator state and decides pass or fail. The model saying "task complete" does not count.

## Test 1: arms and hands only, pelvis fixed (`test1-arms-isaaclab/`)

Isaac Lab 3 with the Newton (MuJoCo Warp) backend at 400 Hz. Task: pick up a 5 cm cube, lift it 10 cm and hold
it for 2 seconds. The model gets joint position commands, FK and IK from the kinematic model, and a noisy cube
position instead of a camera. The prompt has the finger angles from NVIDIA's scripted pinch demo, and the second
prompt version adds lessons from earlier failed attempts, so this is not a cold start.

- Claude Opus 5.5 passed 3 of 3. The fastest run took 21.6 minutes for 29 seconds of robot motion
  (19 programs, 14 minutes of thinking).
- GPT-6 Astra failed twice, then passed in 41 minutes on the second prompt version.
- Gemini 4 Argon passed once in 95 minutes, then ran out of calls on the second prompt version.
- Taking a duvet out of its cover failed completely. After 70 minutes the cover still covered 97% of the duvet.

Prompts: `prompts/system.md` (v1), `system_v2.md` (v2 with lessons), `system_v3_fullhand.md`, `system_v4_bed.md`
(duvet). Note the benchmark caveat at the bottom of `test1-arms-isaaclab/README.md`: three v1 runs had the SDK
changed under them, so their timing numbers are inflated.

## Test 2: free-standing robot (`test2-freestanding-mujoco/`)

MuJoCo. Three tasks: pick the cube, walk 1 m to the table, and carry the cube to a bin 1.3 m to the left.
Three setups:

- **Bare** (`prompts/bare.md`, `sdk/`): raw motor commands (position, gains, torque), IMU, foot force sensors,
  fingertip touch and a head RGB-D camera. No balance controller, no IK, no vision code, nothing trained.
- **Harness 1** (`prompts/harness.md`, `harness/`): hand-written balance, slow stepping, IK and a cube finder.
  Nothing trained.
- **Harness 2** (`prompts/harness2.md`, `harness2/`): a PPO walking policy for the legs (trained in mjlab,
  `plant/walk/policy.onnx`) plus hand-written skills such as walk_to, pick and place_in_box.

One run per cell. Times are wall-clock including thinking. A reset means the model asked for the robot to be
stood back up at the start.

| Setup | Model | Pick | Walk 1 m | Carry to bin |
|---|---|---|---|---|
| Bare | Opus 5.5 | pass, 16.9 min, 2 resets | pass, 48.8 min, 1 fall, 22 resets | pass, 54.5 min, 2 falls, 19 resets |
| Harness 1 | Opus 5.5 | pass, 2.2 min | pass, 12.7 min, 3 falls | fail, 33 min, 10 falls |
| Harness 2 | Fable 5.2 | pass, 0.7 and 1.0 min | fail, 10.6 min, stopped about 15 cm short | pass, 11.2 min, 1 reset |

In the bare runs Opus wrote its own forward kinematics, centre-of-mass estimate, leg IK and an ankle-feedback
balance controller. It tried a LIPM-style dynamic gait first, dropped it, and ended up with slow quasi-static
steps. In the bare carry run it ended up passing the cube to its left hand and throwing it into the bin from
where it stood. The referee only checks that the cube is in the bin and the robot is standing, so that passed.

## Run logs

Every run is in `runs/<run id>/`.

- Test 1: `run.json` (task, model, outcome, timing), `debrief.md`, and per turn `step-NN/prompt.md`,
  `response.md`, `code.py`, `output.txt`, `events.jsonl` (every move and judgment the program made).
- Test 2: `run.json`, `agent_transcript.jsonl` (the full Claude Code session, stream-json), and per program
  `step-NNN/code.py`, `output.txt` and any camera frames the model asked for.

The run ids say what they are, for example `20261115-201514-bare-carry-opus-1`.

## Running it yourself

You need a Linux GPU machine for the simulator (I used RunPod: an RTX 4090 for test 1, any CPU box works for the
MuJoCo plant in test 2) and something that can call the models.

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
  (set `GCP_PROJECT`). `jev.ask()` calls Jev, a fast typed-judgment model, through the TypeSafe API (set
  `TYPESAFE_API_KEY`). It is optional.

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

## License

MIT for my code, prompts and logs (see `LICENSE`). Third-party files keep their own licenses (see above).
