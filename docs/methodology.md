# Methodology

This page describes what the two tests actually do, read from the code in this repository. Each statement about
behaviour links to the file and line where you can check it. Where the README or a prompt says something the code
does not do, the difference is listed under [Where the README or a prompt disagrees with the code](#where-the-readme-or-a-prompt-disagrees-with-the-code).

Everything here is simulation. Most cells in the README tables are a single run.

The code in the repository is the version from the end of each test session. Some of it changed while runs were in
progress (see [Threats to validity](#threats-to-validity)). "The code does X" on this page means the published code.

Contents:

- [Test 1: arms and hands, pelvis fixed](#test-1-arms-and-hands-pelvis-fixed)
- [Test 2: free-standing robot](#test-2-free-standing-robot)
- [Timing numbers](#timing-numbers)
- [What is hand-written and what is trained](#what-is-hand-written-and-what-is-trained)
- [What the model is told beyond the task](#what-the-model-is-told-beyond-the-task)
- [Where the README or a prompt disagrees with the code](#where-the-readme-or-a-prompt-disagrees-with-the-code)
- [Threats to validity](#threats-to-validity)
- [Reproducibility gaps](#reproducibility-gaps)

## Test 1: arms and hands, pelvis fixed

### The simulated robot and scene

- Isaac Lab with the Newton MuJoCo Warp solver. For the cube scene the physics step is 1/400 s with one physics step
  per control step ([`sim/server.py:62-69`](../test1-arms-isaaclab/sim/server.py#L62-L69),
  [`sim/server.py:597-600`](../test1-arms-isaaclab/sim/server.py#L597-L600)). The duvet scene uses 1/960 s with 16
  substeps per control step and the VBD cloth solver
  ([`sim/server.py:65-68`](../test1-arms-isaaclab/sim/server.py#L65-L68),
  [`sim/server.py:601-617`](../test1-arms-isaaclab/sim/server.py#L601-L617)).
- The pelvis cannot move: the root link is fixed and the pelvis body is kinematic
  ([`sim/server.py:144-146`](../test1-arms-isaaclab/sim/server.py#L144-L146)). It stands at (-0.80, 0, 0.93)
  ([`sim/server.py:71`](../test1-arms-isaaclab/sim/server.py#L71)).
- Table top at z = 1.0352, 0.48 m by 0.84 m. The cube is 5 cm and 80 g and starts at (-0.06, -0.15), 2 mm above the
  table ([`sim/server.py:72-76`](../test1-arms-isaaclab/sim/server.py#L72-L76),
  [`sim/server.py:182-192`](../test1-arms-isaaclab/sim/server.py#L182-L192)).
- Joint PD gains: 3000/100 for legs, waist, head, shoulders and elbows, 300/10 for wrists, 10/0.2 for fingers
  ([`sim/server.py:152-168`](../test1-arms-isaaclab/sim/server.py#L152-L168)). Targets outside the joint limits are
  clipped ([`sim/server.py:540-542`](../test1-arms-isaaclab/sim/server.py#L540-L542)).
- The fingers start in NVIDIA's open pinch pose. The flag `--hand_start relaxed` starts them in a relaxed open hand
  instead ([`sim/server.py:35-36`](../test1-arms-isaaclab/sim/server.py#L35-L36),
  [`sim/server.py:79-104`](../test1-arms-isaaclab/sim/server.py#L79-L104)).
- "Vision" is the true cube position plus Gaussian noise. The standard deviation per axis is the launch flag
  `--vision_noise_m`, default 0.005 m ([`sim/server.py:32`](../test1-arms-isaaclab/sim/server.py#L32),
  [`sim/server.py:379-384`](../test1-arms-isaaclab/sim/server.py#L379-L384)). The noise generator is seeded with 0
  when the plant starts ([`sim/server.py:308`](../test1-arms-isaaclab/sim/server.py#L308)). The model gets no camera
  image.
- Every observation includes the contact force on each right fingertip pad and the right palm as
  `right_hand_touch_N`, and the finger tracking lag as `right_finger_lag_rad`
  ([`sim/server.py:341-361`](../test1-arms-isaaclab/sim/server.py#L341-L361),
  [`sim/server.py:363-374`](../test1-arms-isaaclab/sim/server.py#L363-L374)). Joint angles and link positions are
  exact; no noise is added to them.

### Two ways the model was run

Turn-based runs ([`controller/run_episode.py`](../test1-arms-isaaclab/controller/run_episode.py)) are the version 1
runs: run ids ending in `-1`, `-2`, `-1r` and `-1v`. Continuous runs
([`controller/run_harness.py`](../test1-arms-isaaclab/controller/run_harness.py)) are the `-h1`, `-fullhand-1` and
`-cover-off-N` runs. `run.json` of a continuous run has `"harness": "continuous"`.

**Turn-based.** The model has no tools. Each turn the controller builds a new prompt and asks for one reply.

- The prompt is the task, "This is turn N of at most M", the last six earlier turns (code plus the last 3000
  characters of each output) and the latest observation
  ([`controller/run_episode.py:45-54`](../test1-arms-isaaclab/controller/run_episode.py#L45-L54)). The observation in
  the prompt leaves out the leg joints and some fields such as touch
  ([`controller/run_episode.py:38-42`](../test1-arms-isaaclab/controller/run_episode.py#L38-L42)). The program can
  still read them with `robot.observe()`.
- The backends are `claude -p --tools ""`, `codex exec -s read-only`, `agy --mode plan --sandbox` and a plain Vertex AI
  `generateContent` call, all started in an empty temporary folder
  ([`controller/run_episode.py:57`](../test1-arms-isaaclab/controller/run_episode.py#L57),
  [`controller/run_episode.py:91-151`](../test1-arms-isaaclab/controller/run_episode.py#L91-L151)).
- The last fenced Python block in the reply is the program
  ([`controller/run_episode.py:154-157`](../test1-arms-isaaclab/controller/run_episode.py#L154-L157)). A reply without
  one is asked again, up to three attempts; after that the run stops with step status `no_code`
  ([`controller/run_episode.py:198-210`](../test1-arms-isaaclab/controller/run_episode.py#L198-L210)).
- The turn limit defaults to 12 ([`controller/run_episode.py:172`](../test1-arms-isaaclab/controller/run_episode.py#L172)).
  [`controller/bench.py`](../test1-arms-isaaclab/controller/bench.py) ran every lane with 20
  ([`controller/bench.py:30`](../test1-arms-isaaclab/controller/bench.py#L30),
  [`controller/bench.py:39-41`](../test1-arms-isaaclab/controller/bench.py#L39-L41)).

**Continuous.** One agent session per run, acting only through the tool `run_robot_code(code, note)`.

- Claude Code gets an MCP server with that one tool and no other tools
  ([`controller/run_harness.py:74-92`](../test1-arms-isaaclab/controller/run_harness.py#L74-L92)). Codex gets the same
  MCP server in a read-only sandbox ([`controller/run_harness.py:93-106`](../test1-arms-isaaclab/controller/run_harness.py#L93-L106)).
  Gemini on Vertex gets it as a function declaration
  ([`controller/run_harness.py:107-133`](../test1-arms-isaaclab/controller/run_harness.py#L107-L133)).
- The first user message is `Task: <task>` and "Start by observing the robot with run_robot_code.", plus the text of
  an optional `--notes` file and optional `--images`
  ([`controller/run_harness.py:37-39`](../test1-arms-isaaclab/controller/run_harness.py#L37-L39),
  [`controller/run_harness.py:69-82`](../test1-arms-isaaclab/controller/run_harness.py#L69-L82)). The system prompt is
  the file given with `--system`, default `prompts/system_v2.md`
  ([`controller/run_harness.py:34`](../test1-arms-isaaclab/controller/run_harness.py#L34)).
- The tool description is in [`controller/harness_core.py:22-26`](../test1-arms-isaaclab/controller/harness_core.py#L22-L26).
  The tool returns everything the program printed. Standard error (its last 3000 characters) is added only when the
  program exits with an error ([`controller/harness_core.py:77`](../test1-arms-isaaclab/controller/harness_core.py#L77)).
  Output over 8000 characters is cut to the first 2000 and the last 6000
  ([`controller/harness_core.py:102-104`](../test1-arms-isaaclab/controller/harness_core.py#L102-L104)).
- The call budget is `--max-calls`, default 40, and 0 means no limit
  ([`controller/run_harness.py:36`](../test1-arms-isaaclab/controller/run_harness.py#L36),
  [`controller/run_harness.py:63`](../test1-arms-isaaclab/controller/run_harness.py#L63)). The call after the last
  allowed one returns "Tool-call budget used up" and sets the status to `out_of_steps`
  ([`controller/harness_core.py:60-63`](../test1-arms-isaaclab/controller/harness_core.py#L60-L63)). After a program
  prints `TASK_COMPLETE` or `TASK_FAILED`, further calls are refused
  ([`controller/harness_core.py:58-59`](../test1-arms-isaaclab/controller/harness_core.py#L58-L59),
  [`controller/harness_core.py:95-98`](../test1-arms-isaaclab/controller/harness_core.py#L95-L98)).
- Session time limits: 6 hours for Claude Code, 4 hours for Codex
  ([`controller/run_harness.py:91-92`](../test1-arms-isaaclab/controller/run_harness.py#L91-L92),
  [`controller/run_harness.py:105-106`](../test1-arms-isaaclab/controller/run_harness.py#L105-L106)).

### What a program can do

- Every program starts with a preamble that imports the SDK
  ([`controller/run_episode.py:27-28`](../test1-arms-isaaclab/controller/run_episode.py#L27-L28),
  [`controller/harness_core.py:19-21`](../test1-arms-isaaclab/controller/harness_core.py#L19-L21)).
- The SDK offers `robot.observe()`, `robot.move_joints()`, `robot.walk_to()` (documented only in the duvet prompt), the
  kinematic model `kin` (numpy FK and damped least-squares position IK), `jev.ask()`, `log()` and right-hand geometry
  helpers ([`controller/robot_sdk.py:75-145`](../test1-arms-isaaclab/controller/robot_sdk.py#L75-L145),
  [`controller/kin.py:43-102`](../test1-arms-isaaclab/controller/kin.py#L43-L102),
  [`controller/robot_sdk.py:276-304`](../test1-arms-isaaclab/controller/robot_sdk.py#L276-L304)).
- The prompts allow `robot_sdk`, numpy and the standard library, and forbid importing the simulator or calling the
  HTTP API ([`prompts/system.md:11-18`](../test1-arms-isaaclab/prompts/system.md#L11-L18),
  [`prompts/system.md:52`](../test1-arms-isaaclab/prompts/system.md#L52),
  [`prompts/system_v2.md:63`](../test1-arms-isaaclab/prompts/system_v2.md#L63)). Nothing enforces this. The program
  is an ordinary subprocess on the controller machine, using the controller's Python environment and a copy of the
  operator's environment variables ([`controller/run_episode.py:215-220`](../test1-arms-isaaclab/controller/run_episode.py#L215-L220),
  [`controller/harness_core.py:73-76`](../test1-arms-isaaclab/controller/harness_core.py#L73-L76)). It can reach every
  plant endpoint, including `/truth` and `/reset`
  ([`sim/server.py:562-583`](../test1-arms-isaaclab/sim/server.py#L562-L583)). No published program does: searching
  every `step-*/code.py` in `test1-arms-isaaclab/runs` for `truth`, `urllib`, `requests`, `/reset` and `18765` finds
  nothing.
- Wall-time limit per program: 1800 s in turn-based runs, 3600 s in continuous runs
  ([`controller/run_episode.py:218-223`](../test1-arms-isaaclab/controller/run_episode.py#L218-L223),
  [`controller/harness_core.py:74-79`](../test1-arms-isaaclab/controller/harness_core.py#L74-L79)). There is no limit
  on robot time per program.
- A run is marked complete or failed when a program's output contains the string `TASK_COMPLETE` or `TASK_FAILED`
  ([`controller/run_episode.py:235-237`](../test1-arms-isaaclab/controller/run_episode.py#L235-L237),
  [`controller/harness_core.py:95-98`](../test1-arms-isaaclab/controller/harness_core.py#L95-L98)). That ends the
  model's turn. It does not decide pass or fail.

### Physics is frozen while the model thinks

- The plant's main loop takes one request at a time from a queue. When there is none it only renders the viewer
  ([`sim/server.py:685-692`](../test1-arms-isaaclab/sim/server.py#L685-L692)).
- Physics steps only inside `act`, `walk` and `reset`
  ([`sim/server.py:548-559`](../test1-arms-isaaclab/sim/server.py#L548-L559),
  [`sim/server.py:484-498`](../test1-arms-isaaclab/sim/server.py#L484-L498),
  [`sim/server.py:519`](../test1-arms-isaaclab/sim/server.py#L519)). `obs`, `truth`, `model` and `info` read state
  without stepping.
- A watched move is sent as slices of one motion. The first slice fixes start and goal, later slices continue the
  same cosine profile ([`sim/server.py:521-550`](../test1-arms-isaaclab/sim/server.py#L521-L550)). Between slices the
  SDK asks Jev, and physics waits for the answer.

### The Jev watchdog

- `move_joints` has `watch=True` by default
  ([`controller/robot_sdk.py:98-99`](../test1-arms-isaaclab/controller/robot_sdk.py#L98-L99)). Unless `watch=False`
  or the move is shorter than 0.3 s ([`controller/robot_sdk.py:112`](../test1-arms-isaaclab/controller/robot_sdk.py#L112)),
  it runs in `max(2, round(duration / 0.2))` slices
  ([`controller/robot_sdk.py:122`](../test1-arms-isaaclab/controller/robot_sdk.py#L122)). After every slice but the
  last, Jev gets the stop question and a dict of facts, and the move stops if P(stop) > 0.6
  ([`controller/robot_sdk.py:125-136`](../test1-arms-isaaclab/controller/robot_sdk.py#L125-L136),
  [`controller/robot_sdk.py:248-254`](../test1-arms-isaaclab/controller/robot_sdk.py#L248-L254)).
- The facts are computed from the noisy vision reading
  ([`controller/robot_sdk.py:151-157`](../test1-arms-isaaclab/controller/robot_sdk.py#L151-L157),
  [`controller/robot_sdk.py:160-192`](../test1-arms-isaaclab/controller/robot_sdk.py#L160-L192)).
- Jev is a call to the TypeSafe API with a key from `TYPESAFE_API_KEY` or the macOS keychain
  ([`controller/robot_sdk.py:201-209`](../test1-arms-isaaclab/controller/robot_sdk.py#L201-L209)). Without a key, a
  watched move raises an error.

### Referee

**Cube task** ([`controller/run_episode.py:242-249`](../test1-arms-isaaclab/controller/run_episode.py#L242-L249),
[`controller/run_harness.py:151-163`](../test1-arms-isaaclab/controller/run_harness.py#L151-L163)):

1. When the model has stopped, read the true height of the cube's bottom above the table: cube centre z minus 0.025
   minus 1.0352 ([`sim/server.py:446-455`](../test1-arms-isaaclab/sim/server.py#L446-L455)).
2. Let the robot hold its current targets for 2.0 s of robot time and read it again.
3. Pass if both readings are at least 0.10 m.

That is the whole check. It does not look at what supports the cube or whether the model claimed success
(`ai_claimed_complete` is recorded separately). Continuous runs also record the touch forces at the end and the parts
pressing with more than 0.2 N, but these do not change the verdict
([`controller/run_harness.py:153`](../test1-arms-isaaclab/controller/run_harness.py#L153),
[`controller/run_harness.py:160-162`](../test1-arms-isaaclab/controller/run_harness.py#L160-L162)).

**Duvet task** ([`controller/run_harness.py:137-149`](../test1-arms-isaaclab/controller/run_harness.py#L137-L149)):
pass if `cover_on_duvet < 0.10` and the duvet's centre is higher than 0.45 m. `cover_on_duvet` is the share of every
third duvet particle that has cover cloth both above and below it within 4 cm sideways
([`sim/bed.py:225-239`](../test1-arms-isaaclab/sim/bed.py#L225-L239)). After every call the harness keeps the lowest
value seen as `min_cover_on_duvet` ([`controller/harness_core.py:93-94`](../test1-arms-isaaclab/controller/harness_core.py#L93-L94)).
None of the four published duvet runs has a `referee` block.

### Resets and falls

- A run starts with `POST /reset`: robot, targets and cube go back to the start, then 0.5 s of settling
  ([`controller/run_harness.py:59`](../test1-arms-isaaclab/controller/run_harness.py#L59),
  [`controller/run_episode.py:186`](../test1-arms-isaaclab/controller/run_episode.py#L186) with `--reset`, which
  `bench.py` always passes; [`sim/server.py:501-519`](../test1-arms-isaaclab/sim/server.py#L501-L519)).
- Reset does not set the robot clock back to zero, so `sim_time` at the start of a run is whatever the plant had
  accumulated before.
- The SDK has no reset, so the model cannot reset during a run. There are no falls: the pelvis is fixed.

## Test 2: free-standing robot

### The simulated robot and scene

- MuJoCo 4.0.1 on CPU ([`pod/setup.sh:9-10`](../test2-freestanding-mujoco/pod/setup.sh#L9-L10)). One tick is 20 ms,
  ten physics steps of 2 ms ([`plant/server.py:8`](../test2-freestanding-mujoco/plant/server.py#L8),
  [`plant/server.py:33`](../test2-freestanding-mujoco/plant/server.py#L33),
  [`plant/server.py:68`](../test2-freestanding-mujoco/plant/server.py#L68),
  [`plant/export_model.py:104`](../test2-freestanding-mujoco/plant/export_model.py#L104)). The plant sets
  `noslip_iterations = 4` so a held object does not creep out of a firm grip
  ([`plant/server.py:64`](../test2-freestanding-mujoco/plant/server.py#L64)).
- Scene: table top at z = 1.00 spanning x 0.30 to 0.90 and y -0.45 to 0.45; a 5 cm, 80 g cube at (0.40, -0.17); a
  bin 0.40 m square with its floor at 0.80 m and 0.10 m walls, centred at (0, 1.30)
  ([`plant/export_model.py:28-32`](../test2-freestanding-mujoco/plant/export_model.py#L28-L32),
  [`plant/export_model.py:49-61`](../test2-freestanding-mujoco/plant/export_model.py#L49-L61)).
- The pelvis starts at x = 0 for pick and carry and at x = -1.0 for walk
  ([`plant/server.py:35`](../test2-freestanding-mujoco/plant/server.py#L35),
  [`plant/server.py:125`](../test2-freestanding-mujoco/plant/server.py#L125)).
- Sensors ([`plant/server.py:190-236`](../test2-freestanding-mujoco/plant/server.py#L190-L236)): joint position,
  velocity and torque, pelvis IMU, sole force and centre of pressure, normal force on each fingertip pad, and odometry.
  Odometry is the true pelvis position with 5 mm Gaussian noise on x and y and 0.004 rad on yaw
  ([`plant/server.py:233-235`](../test2-freestanding-mujoco/plant/server.py#L233-L235)), seeded with 0
  ([`plant/server.py:97`](../test2-freestanding-mujoco/plant/server.py#L97)). Joint, IMU and touch readings are
  exact.
- The cube's position is not in the observation. The only way to find it is the head camera: 480 x 640 RGB and depth
  ([`plant/server.py:256-269`](../test2-freestanding-mujoco/plant/server.py#L256-L269)).

### How the model is run

- Only Claude models, through Claude Code: `claude -p` with one MCP tool, no other tools, no settings files, in an
  empty temporary folder, with `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` removed from its environment
  ([`controller/adapters/claude_code.py:24-36`](../test2-freestanding-mujoco/controller/adapters/claude_code.py#L24-L36)). Defaults are model `opus` and
  effort `xhigh` ([`controller/run.py:34-35`](../test2-freestanding-mujoco/controller/run.py#L34-L35)); the Harness 2
  runs record `claude-fable-5-2:high`.
- System prompt: `prompts/<setup>.md` ([`controller/run.py:45`](../test2-freestanding-mujoco/controller/run.py#L45)).
  First user message: `Task: <task>` and "Start by observing the robot with run_robot_code."
  ([`controller/run.py:54`](../test2-freestanding-mujoco/controller/run.py#L54)). The task texts are in
  [`controller/core.py:25-34`](../test2-freestanding-mujoco/controller/core.py#L25-L34).
- Each tool call sends the code over SSH to the robot machine, where `plant/exec_code.py` runs it
  ([`controller/core.py:84-102`](../test2-freestanding-mujoco/controller/core.py#L84-L102)). The tool returns the
  printed output, cut to the first 2500 and last 6000 characters when it is over 9000, followed by
  `[call n of 60; k left]`, plus up to four PNG images
  ([`controller/core.py:127-130`](../test2-freestanding-mujoco/controller/core.py#L127-L130),
  [`plant/exec_code.py:60-68`](../test2-freestanding-mujoco/plant/exec_code.py#L60-L68),
  [`controller/robot_mcp.py:47-54`](../test2-freestanding-mujoco/controller/robot_mcp.py#L47-L54)).
- Limits: 60 calls ([`controller/run.py:36`](../test2-freestanding-mujoco/controller/run.py#L36),
  [`controller/core.py:92-94`](../test2-freestanding-mujoco/controller/core.py#L92-L94)); a 3-hour session
  ([`controller/run.py:37`](../test2-freestanding-mujoco/controller/run.py#L37),
  [`controller/adapters/claude_code.py:34-38`](../test2-freestanding-mujoco/controller/adapters/claude_code.py#L34-L38)); per program 180 s of robot
  time in bare and 300 s in the harness setups, and 900 s of wall time
  ([`plant/setups.py:16-17`](../test2-freestanding-mujoco/plant/setups.py#L16-L17),
  [`plant/exec_code.py:59`](../test2-freestanding-mujoco/plant/exec_code.py#L59),
  [`plant/exec_code.py:79-86`](../test2-freestanding-mujoco/plant/exec_code.py#L79-L86)). The published runs had 300 s
  in every setup. When the robot-time budget is used up, the next `step` returns an error
  ([`plant/server.py:343-348`](../test2-freestanding-mujoco/plant/server.py#L343-L348)).
- The working folder `/srv/ai/<run id>` survives between programs
  ([`plant/exec_code.py:25`](../test2-freestanding-mujoco/plant/exec_code.py#L25),
  [`plant/exec_code.py:38-41`](../test2-freestanding-mujoco/plant/exec_code.py#L38-L41)). Both harnesses keep their
  state there in `.h2_state.pkl` ([`harness/h2.py:42`](../test2-freestanding-mujoco/harness/h2.py#L42),
  [`harness/h2.py:214-219`](../test2-freestanding-mujoco/harness/h2.py#L214-L219)).

### What a program can import and read

- Programs run as the unprivileged user `ai` with a short, fixed environment
  ([`plant/exec_code.py:50-58`](../test2-freestanding-mujoco/plant/exec_code.py#L50-L58)).
- `PYTHONPATH` is `/srv/sdk/bare` in the bare setup and `/srv/sdk/<setup>:/srv/sdk/bare` otherwise
  ([`plant/exec_code.py:50`](../test2-freestanding-mujoco/plant/exec_code.py#L50)). The Python environment for bare
  has numpy, scipy, Pillow and OpenCV; the one for the harness setups also has MuJoCo 4.0.1
  ([`plant/exec_code.py:51`](../test2-freestanding-mujoco/plant/exec_code.py#L51),
  [`pod/setup.sh:11-14`](../test2-freestanding-mujoco/pod/setup.sh#L11-L14)).
- Readable for the program: the SDK and harness copies, `kinematics.json` and `robot_only.mjb`
  ([`pod/install.sh:5-13`](../test2-freestanding-mujoco/pod/install.sh#L5-L13)). The project folder, with the plant,
  the scene and the run records, is closed with `chmod 700`
  ([`pod/install.sh:16-17`](../test2-freestanding-mujoco/pod/install.sh#L16-L17)). The SDK and harness source is
  readable, and two harness runs printed it with `inspect.getsource`
  (`runs/20261115-194710-harness-pick-opus-1/step-003/code.py`,
  `runs/20261115-194715-harness-walk-opus-1/step-005/code.py`).
- `robot_only.mjb` is the robot alone on a floor plane with full dynamics
  ([`plant/export_model.py:95-114`](../test2-freestanding-mujoco/plant/export_model.py#L95-L114),
  [`plant/export_model.py:171-172`](../test2-freestanding-mujoco/plant/export_model.py#L171-L172)). The harnesses load
  it with contacts switched off for kinematics, centre of mass and gravity torques
  ([`harness/h2.py:25-26`](../test2-freestanding-mujoco/harness/h2.py#L25-L26)). In the harness setups, where MuJoCo is
  installed, a program could load the same file and simulate the robot standing on a floor. No published program
  imports `mujoco` itself or calls `mj_step`.

### The three setups

| Setup | Prompt | Imports | What the code gives the model |
|---|---|---|---|
| Bare | [`prompts/bare.md`](../test2-freestanding-mujoco/prompts/bare.md) | `robot_sdk` | Raw motor commands (position target, gains, feed-forward torque), sensors, head camera, `reset` ([`sdk/robot_sdk.py:72-152`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L72-L152)) |
| Harness 1 | [`prompts/harness.md`](../test2-freestanding-mujoco/prompts/harness.md) | `h2`, `jev` | Hand-written balance controller, slow stepping, IK, pinch grasp, colour-and-depth cube finder ([`harness/h2.py:1-8`](../test2-freestanding-mujoco/harness/h2.py#L1-L8)). Jev only when the program calls it |
| Harness 2 | [`prompts/harness2.md`](../test2-freestanding-mujoco/prompts/harness2.md) | `h2` | Trained walking policy for the legs, hand-written servo and skills, Jev watching every skill ([`harness2/h2.py:1-10`](../test2-freestanding-mujoco/harness2/h2.py#L1-L10)) |

The bare SDK also has `robot.locomotion()`, which switches on the trained walking policy
([`sdk/robot_sdk.py:137-147`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L137-L147)); Harness 2 uses the same SDK.
Only Harness 2 may switch the policy on ([`plant/setups.py:18`](../test2-freestanding-mujoco/plant/setups.py#L18)).
Before every program, `exec_code.py` sends the plant the rules of the run's setup over the operator socket
([`plant/exec_code.py:59`](../test2-freestanding-mujoco/plant/exec_code.py#L59),
[`plant/server.py:364-366`](../test2-freestanding-mujoco/plant/server.py#L364-L366)), and the plant refuses a `step`
that would switch the policy on, before it applies anything in it
([`plant/server.py:312-314`](../test2-freestanding-mujoco/plant/server.py#L312-L314)). The program gets a `RobotError`
that says so. The bare prompt does not mention the call. The published runs had a plant that would have run the policy
for any setup ([`plant/server.py:321-330`](../test2-freestanding-mujoco/plant/server.py#L321-L330)); no published bare
or Harness 1 program calls it.

### Physics is frozen while the model thinks

- The plant advances time only on a `step` request, by `n` ticks
  ([`plant/server.py:312-347`](../test2-freestanding-mujoco/plant/server.py#L312-L347)). `obs`, `camera` and `info` do
  not step. The only background thread renders camera images on request
  ([`plant/server.py:238-254`](../test2-freestanding-mujoco/plant/server.py#L238-L254)).
- The SDK's `step()` and `move_joints()` are the only calls that send `step`
  ([`sdk/robot_sdk.py:113-135`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L113-L135)). Between programs nothing
  sends it.
- In Harness 2, Jev is asked every 20 ticks (0.4 s of robot time) during a watched skill, and a stop takes effect at
  the next check ([`harness2/h2.py:392-419`](../test2-freestanding-mujoco/harness2/h2.py#L392-L419)). Robot time does
  not move while Jev answers, so this one-check delay is how the harness stands in for Jev's answer time. If Jev
  cannot be reached the skill carries on with P(stop) = 0
  ([`harness2/h2.py:414-417`](../test2-freestanding-mujoco/harness2/h2.py#L414-L417)).

### Falls and resets

- **Fall.** On any tick, if the robot is not already marked fallen and the pelvis is lower than 0.55 m or its up axis
  has a vertical component below 0.5, `falls` goes up by one and the first fall time is kept
  ([`plant/server.py:161-168`](../test2-freestanding-mujoco/plant/server.py#L161-L168)). The mark stays until a reset
  ([`plant/server.py:133`](../test2-freestanding-mujoco/plant/server.py#L133)), so one fall counts once however long
  the robot lies on the floor.
- **Reset.** `robot.reset()` sends `reset` on the robot socket
  ([`sdk/robot_sdk.py:149-152`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L149-L152)). The plant puts the robot
  standing at the scenario start, puts the cube back on the table, keeps the clock running and adds one to `resets`
  ([`plant/server.py:117-140`](../test2-freestanding-mujoco/plant/server.py#L117-L140),
  [`plant/server.py:350-352`](../test2-freestanding-mujoco/plant/server.py#L350-L352)). A reset during carry
  therefore also undoes any progress with the cube.
- A reset asked for before the pelvis crosses the fall thresholds counts as a reset and not as a fall. That is why the
  bare walk run has 22 resets and 1 fall.
- Each run gets a fresh plant process ([`controller/run.py:47`](../test2-freestanding-mujoco/controller/run.py#L47),
  [`pod/start_robot.sh:7-9`](../test2-freestanding-mujoco/pod/start_robot.sh#L7-L9)), so counters and clock start at
  zero. The initial reset is not counted ([`plant/server.py:114`](../test2-freestanding-mujoco/plant/server.py#L114)).

### Referee

The referee runs after the session ends ([`controller/run.py:64-78`](../test2-freestanding-mujoco/controller/run.py#L64-L78)).

- `upright` = not marked fallen, pelvis up-axis vertical component > 0.95 and pelvis height > 0.85 m
  ([`controller/referee.py:29`](../test2-freestanding-mujoco/controller/referee.py#L29)).
- **Pick** passes if `max_lift_hold_s >= 2.0`, `upright` and not leaning at the end
  ([`controller/referee.py:36-37`](../test2-freestanding-mujoco/controller/referee.py#L36-L37)). `max_lift_hold_s` is the
  longest unbroken stretch of ticks with the cube's bottom at least 0.10 m above z = 1.00, the pelvis above 0.80 m and
  its up-axis component above 0.90 ([`plant/server.py:183-187`](../test2-freestanding-mujoco/plant/server.py#L183-L187)).
- **Walk** passes if `upright`, |pelvis x| < 0.15 m, |pelvis y| < 0.20 m and not leaning
  ([`controller/referee.py:38-40`](../test2-freestanding-mujoco/controller/referee.py#L38-L40)).
- **Carry** passes if the cube is in the bin and the robot is `upright`
  ([`controller/referee.py:41-42`](../test2-freestanding-mujoco/controller/referee.py#L41-L42)). In the bin means |x| < 0.19,
  |y - 1.30| < 0.19 and 0.78 < z < 0.95 for the cube centre
  ([`plant/server.py:297`](../test2-freestanding-mujoco/plant/server.py#L297)).
- **Leaning** is any contact between a robot part other than the soles and the hands and anything outside the robot,
  floor and cube included ([`plant/server.py:271-287`](../test2-freestanding-mujoco/plant/server.py#L271-L287)). It is
  checked only at the end.
- Recorded but not used for the verdict: falls, resets, first fall time, highest cube lift, time with a hand on the
  furniture, which hand parts touched which furniture, and whether the model claimed success
  ([`controller/referee.py:57-63`](../test2-freestanding-mujoco/controller/referee.py#L57-L63),
  [`plant/server.py:169-182`](../test2-freestanding-mujoco/plant/server.py#L169-L182)).
- A `stand` task exists in the code with its own rule ([`controller/core.py:32-33`](../test2-freestanding-mujoco/controller/core.py#L32-L33),
  [`controller/referee.py:43-44`](../test2-freestanding-mujoco/controller/referee.py#L43-L44)). There are no published runs
  of it.

What the referee does not check:

- The walk task says "stand still on its own feet for at least 3 seconds"
  ([`controller/core.py:28-29`](../test2-freestanding-mujoco/controller/core.py#L28-L29)). Nothing measures stillness.
- In pick, the 2-second hold does not require the hand to touch the cube or the robot to be free of the table during
  the hold.
- In carry, how the cube reached the bin. In the bare carry run the cube rose to 0.7542 m above the table top
  (`max_cube_lift_m`) while the pelvis ended at (-0.0068, -0.001), 1.3 m from the bin: the robot threw it
  (`runs/20261115-201514-bare-carry-opus-1/run.json`).
- Hand contact with furniture. The Harness 2 carry pass had a hand on the furniture for 11.1 s
  (`hand_on_furniture_s` in `runs/20261115-214121-h2-carry-fable-2/run.json`).

## Timing numbers

| Number | Test 1 turn-based | Test 1 continuous | Test 2 |
|---|---|---|---|
| Wall time in the README | `finished - started` (there is no `last_tool_return`) | `last_tool_return - started` | `last_tool_return - started` |
| Thinking time | sum of `llm_wall_s`: duration of the model CLI call that produced the turn ([`run_episode.py:96`](../test1-arms-isaaclab/controller/run_episode.py#L96), [`run_episode.py:150`](../test1-arms-isaaclab/controller/run_episode.py#L150)) | sum of `llm_wall_s`: time from the previous tool return (or the run start) to this tool call ([`harness_core.py:64`](../test1-arms-isaaclab/controller/harness_core.py#L64), [`harness_core.py:69`](../test1-arms-isaaclab/controller/harness_core.py#L69)) | same as test 1 continuous ([`core.py:98-99`](../test2-freestanding-mujoco/controller/core.py#L98-L99)) |
| Execution time | sum of `exec_wall_s`: program run plus reading `/obs` and `/truth` ([`run_episode.py:215-231`](../test1-arms-isaaclab/controller/run_episode.py#L215-L231)) | same ([`harness_core.py:72-89`](../test1-arms-isaaclab/controller/harness_core.py#L72-L89)) | measured on the robot machine from program start to after the final truth read ([`exec_code.py:55-70`](../test2-freestanding-mujoco/plant/exec_code.py#L55-L70)); excludes SSH |
| Robot time | `sim_time`, advanced by one control period (1/400 s in the cube scene) per control step ([`server.py:498`](../test1-arms-isaaclab/sim/server.py#L498), [`server.py:558`](../test1-arms-isaaclab/sim/server.py#L558)) | same | MuJoCo `time`; `referee.robot_time_s` is the total |

Things to know when reading them:

- Continuous "thinking time" is everything between two tool calls: generation, CLI and MCP overhead, and rate-limit
  waits. The first call also includes starting the agent session.
- In turn-based runs a retried model call keeps only the last attempt's metadata, so time spent on earlier failed
  attempts is in the wall time but not in `llm_wall_s`
  ([`run_episode.py:198-205`](../test1-arms-isaaclab/controller/run_episode.py#L198-L205)).
- Test 1 `sim_time` is never set back to zero while a plant runs
  ([`server.py:501-519`](../test1-arms-isaaclab/sim/server.py#L501-L519)). Robot time for a run is the last
  `sim_time_after` minus the first `sim_time_before`. The README's "29 seconds of robot motion" for the fastest Opus run
  is the clock at the end (28.68 s); the run itself moved the robot for 23.2 s, because the clock already read 5.5 s at
  its start (`runs/20261103-132659-opus-5.5-xhigh-h1/run.json`).
- In three test 1 runs the SDK was changed mid-run and each watched move replayed its full duration per slice
  ([test 1 README caveat](../test1-arms-isaaclab/README.md#benchmark-caveat-03112026)). The logs show it: in
  `opus-5.5-xhigh-2` turn 8, six moves of 0.6 s advanced the clock by 18.0 s. Robot and execution times of
  `opus-5.5-xhigh-2` (from turn 8), `astra-xhigh-2` (from turn 13) and `gemini-4-argon-high-1v` (from turn 2) are
  inflated. The Gemini pass in the README (95 minutes) is one of these runs.
- Test 2 robot time includes time before resets. A reset keeps the clock
  ([`plant/server.py:121`](../test2-freestanding-mujoco/plant/server.py#L121),
  [`plant/server.py:127`](../test2-freestanding-mujoco/plant/server.py#L127)).
- The test 1 referee's 2-second hold happens after the last program and is not in any step's robot time.

[run-format.md](run-format.md#recomputing-the-readme-numbers) has a script that recomputes every README number from
the logs.

## What is hand-written and what is trained

| Setup | Hand-written | Trained or learned |
|---|---|---|
| Test 1 (all prompt versions) | Plant PD control, cosine joint interpolation ([`server.py:521-560`](../test1-arms-isaaclab/sim/server.py#L521-L560)); FK and position IK in numpy ([`kin.py`](../test1-arms-isaaclab/controller/kin.py)); hand geometry helpers ([`robot_sdk.py:273-304`](../test1-arms-isaaclab/controller/robot_sdk.py#L273-L304)) | Jev, an external judgment model, watches every move by default and answers `jev.ask` ([`robot_sdk.py:195-267`](../test1-arms-isaaclab/controller/robot_sdk.py#L195-L267)). The pelvis is fixed, so no balance controller is needed |
| Test 2 bare | Plant PD motors only ([`plant/server.py:149-158`](../test2-freestanding-mujoco/plant/server.py#L149-L158)). Everything else is written by the model during the run | None. The plant refuses the trained walking policy in this setup; in the published runs `robot.locomotion()` could have reached it, and no program called it |
| Test 2 Harness 1 | Balance (centre of mass and capture point with ankle torques, [`harness/h2.py:319-378`](../test2-freestanding-mujoco/harness/h2.py#L319-L378)), slow stepping ([`harness/h2.py:472-552`](../test2-freestanding-mujoco/harness/h2.py#L472-L552)), MuJoCo-Jacobian IK, pinch grasp from a precomputed table, colour threshold cube finder ([`harness/h2.py:799-817`](../test2-freestanding-mujoco/harness/h2.py#L799-L817)) | Jev, only when the program asks |
| Test 2 Harness 2 | Hand servo, grip reflex, `walk_to` steering on top of the policy, `pick`, `carry`, `place_in_box`, cube finder ([`harness2/h2.py:283-351`](../test2-freestanding-mujoco/harness2/h2.py#L283-L351), [`harness2/h2.py:471-579`](../test2-freestanding-mujoco/harness2/h2.py#L471-L579), [`harness2/h2.py:811-964`](../test2-freestanding-mujoco/harness2/h2.py#L811-L964)) | Leg policy `plant/walk/policy.onnx`, run by the plant every tick while locomotion is on ([`plant/walk/walker.py:155-168`](../test2-freestanding-mujoco/plant/walk/walker.py#L155-L168)); Jev watching every skill |

About the walking policy: the repo has the exported ONNX file and
[`policy_spec.json`](../test2-freestanding-mujoco/plant/walk/policy_spec.json), which describes observations, actions,
gains, training stages and randomisation. The checkpoint path names `rsl_rl` and the note says "interim: run ft1
iteration 2600" ([`policy_spec.json:3-4`](../test2-freestanding-mujoco/plant/walk/policy_spec.json#L3-L4)). The
training code is not in the repo, so the README's "PPO" cannot be checked here. The policy reads the true pelvis
orientation, angular velocity and joint states from the simulator with no noise
([`plant/walk/walker.py:135-153`](../test2-freestanding-mujoco/plant/walk/walker.py#L135-L153)).

`harness/pinch_table.json` and `harness2/pinch_table.json` (finger shapes by opening width) are read by the
harnesses ([`harness/h2.py:627-633`](../test2-freestanding-mujoco/harness/h2.py#L627-L633)); the script that made
them is not in the repo.

## What the model is told beyond the task

Test 1:

- v1 gives the joint values of NVIDIA's scripted right-hand pinch
  ([`prompts/system.md:46`](../test1-arms-isaaclab/prompts/system.md#L46)) and the table and pelvis coordinates
  ([`prompts/system.md:43-45`](../test1-arms-isaaclab/prompts/system.md#L43-L45)).
- v2 adds the open version of that pinch, the cube's start position, the height an earlier run lifted it to, the
  hand's measured sag under load, and nine lessons from earlier attempts at the same task
  ([`prompts/system_v2.md:42-59`](../test1-arms-isaaclab/prompts/system_v2.md#L42-L59)). The repo does not say which
  runs the lessons came from.
- v3 (whole hand) gives a step-by-step whole-hand grasp recipe and the general lessons
  ([`prompts/system_v3_fullhand.md:58-81`](../test1-arms-isaaclab/prompts/system_v3_fullhand.md#L58-L81)).
- v4 (duvet) gives facts measured in an earlier gripping test and reference images of people handling a duvet cover
  ([`prompts/system_v4_bed.md:56-64`](../test1-arms-isaaclab/prompts/system_v4_bed.md#L56-L64)). The images are not
  in the repo.
- Continuous runs can have extra notes appended to the first message
  ([`controller/run_harness.py:70-71`](../test1-arms-isaaclab/controller/run_harness.py#L70-L71)). No continuous test 1
  run folder has its transcript, so whether notes were used cannot be checked.

Test 2:

- All prompts give the table and bin geometry; the bare prompt says the cube lies on the table without coordinates
  ([`prompts/bare.md:50`](../test2-freestanding-mujoco/prompts/bare.md#L50)).
- The harness prompts say where to aim a grasp on a box (18 mm or 24 mm below the top face) and how to call each skill
  ([`prompts/harness.md:42`](../test2-freestanding-mujoco/prompts/harness.md#L42),
  [`prompts/harness2.md:46-48`](../test2-freestanding-mujoco/prompts/harness2.md#L46-L48)).
- The harnesses were developed against the same scenes. The developer scripts in
  [`tests/`](../test2-freestanding-mujoco/tests/) (pick, walk, carry and others) run harness code against the
  benchmark scenarios through [`pod/dev.sh`](../test2-freestanding-mujoco/pod/dev.sh). `place_in_box` defaults
  (`half=0.13`, `top_z=0.90`) match this bin ([`harness2/h2.py:935`](../test2-freestanding-mujoco/harness2/h2.py#L935)).

## Where the README or a prompt disagrees with the code

1. **Bare robot-time budget (fixed).** The bare prompt says 180 s of robot time per program
   ([`prompts/bare.md:9`](../test2-freestanding-mujoco/prompts/bare.md#L9)). The published runs had 300 s in every
   setup. The code now gives bare 180 s and the harness setups 300 s, as their prompts say
   ([`plant/setups.py:16`](../test2-freestanding-mujoco/plant/setups.py#L16)), and `tests/test_setups.py` fails if a
   prompt and the code disagree. No published bare program used more than 49.84 s of robot time (step 47 of
   `runs/20261115-201514-bare-carry-opus-1`), so none would have run differently.
2. **"Nothing trained" in bare (fixed).** The bare prompt says there is no walking controller
   ([`prompts/bare.md:3`](../test2-freestanding-mujoco/prompts/bare.md#L3)) and the README says nothing in bare is
   trained ([`README.md:53-54`](../README.md#L53-L54)). The bare SDK exposes the trained walking policy through
   `robot.locomotion()`, and in the published runs the plant ran it for any setup. It now refuses it in bare and
   Harness 1 (see [The three setups](#the-three-setups)). The published bare runs never call it, so their results
   stand.
3. **Touch sensing in test 1.** The test 1 README says fingertip touch is not exposed
   ([`test1-arms-isaaclab/README.md:38`](../test1-arms-isaaclab/README.md#L38)). Every observation includes
   `right_hand_touch_N` ([`sim/server.py:355`](../test1-arms-isaaclab/sim/server.py#L355)), and the v3 prompt documents
   it.
4. **Vision noise in test 1.** The v2 and v3 prompts say the vision system averages several frames and is noisy by
   about 2 mm ([`prompts/system_v2.md:24`](../test1-arms-isaaclab/prompts/system_v2.md#L24),
   [`prompts/system_v3_fullhand.md:24`](../test1-arms-isaaclab/prompts/system_v3_fullhand.md#L24)). The code does not
   average; the noise is a launch flag with a 5 mm default
   ([`sim/server.py:32`](../test1-arms-isaaclab/sim/server.py#L32),
   [`sim/server.py:382`](../test1-arms-isaaclab/sim/server.py#L382)). Comparing `cube_after` with
   `truth_after.cube_true` in the logs gives a standard deviation per axis of 4.1 to 5.3 mm for the v1 runs and 2.1 to
   2.5 mm for the v2 and v3 runs, so the plant was restarted with a different flag between them. The flag is not
   recorded in `run.json`. The test 1 README says about 5 mm.
5. **Jev is not optional in test 1.** The README calls `jev.ask()` optional
   ([`README.md:82-83`](../README.md#L82-L83)). In test 1 every `move_joints` call of 0.3 s or longer asks Jev unless
   the program passes `watch=False` ([`controller/robot_sdk.py:112-136`](../test1-arms-isaaclab/controller/robot_sdk.py#L112-L136)),
   and the v2, v3 and v4 prompts tell the model to keep watching on near the cube or the bedding.
6. **"29 seconds of robot motion".** The README figure for the fastest Opus run
   ([`README.md:20-21`](../README.md#L20-L21)) is the absolute clock at the end. The run moved the robot for 23.2 s
   (see [Timing numbers](#timing-numbers)).
7. **"After 70 minutes the cover still covered 97% of the duvet."** ([`README.md:24`](../README.md#L24)) In
   `opus-5.5-xhigh-cover-off-3`, 97% (0.969) is the lowest value reached during the run (`min_cover_on_duvet`); after
   the last call `truth_after.cover_on_duvet` was 1.0. No duvet run has a referee block. A fourth duvet run,
   `cover-off-4` (53 calls, lowest value 0.982, status still `running`), is not mentioned in the README.
8. **Furniture contact in Harness 2.** The Harness 2 prompt says "The hand must never touch the furniture; the referee
   measures it" ([`prompts/harness2.md:46`](../test2-freestanding-mujoco/prompts/harness2.md#L46)). The referee records
   it but does not use it for the verdict ([`controller/referee.py:41-42`](../test2-freestanding-mujoco/controller/referee.py#L41-L42),
   [`controller/referee.py:61`](../test2-freestanding-mujoco/controller/referee.py#L61)); the passing carry run had 11.1 s of
   hand contact.
9. **"It cannot touch the simulator."** ([`README.md:10`](../README.md#L10)) In test 1 the program can reach every
   plant endpoint, including ground truth and reset; only the prompt forbids it. In test 2 the operator socket is
   root-only and that holds.
10. **"The model gets one tool."** ([`README.md:9`](../README.md#L9)) The v1 test 1 runs had no tools; the model
    answered with a code block that the controller ran.
11. **Run folder contents.** The READMEs list `prompt.md`, `response.md`, `code.py`, `output.txt` and `events.jsonl`
    per test 1 turn ([`README.md:60-61`](../README.md#L60-L61)). Continuous test 1 runs have only `code.py` and
    `output.txt` per step (events are inside `run.json`), `debrief.md` exists for one run, and no run folder in either
    test has the `system.md` the controllers write
    ([`controller/run_episode.py:180`](../test1-arms-isaaclab/controller/run_episode.py#L180),
    [`controller/run_harness.py:56`](../test1-arms-isaaclab/controller/run_harness.py#L56),
    [`controller/run.py:46`](../test2-freestanding-mujoco/controller/run.py#L46)). Continuous test 1 runs also lack the
    `agent_transcript.jsonl` that [`controller/run_harness.py:72`](../test1-arms-isaaclab/controller/run_harness.py#L72)
    writes.
12. **Pick aim point in Harness 1.** The prompt says about 18 mm below the box's top face
    ([`prompts/harness.md:42`](../test2-freestanding-mujoco/prompts/harness.md#L42)); the code's docstring says about
    15 mm ([`harness/h2.py:704`](../test2-freestanding-mujoco/harness/h2.py#L704)).
13. **`run.py` docstring.** It lists only `bare` and `harness` and says nothing in either is trained
    ([`controller/run.py:3-8`](../test2-freestanding-mujoco/controller/run.py#L3-L8)); the script also runs `harness2`
    ([`controller/run.py:31`](../test2-freestanding-mujoco/controller/run.py#L31)).
14. **Rebuilding the MuJoCo scene.** The README says the build script makes the `.mjb` files from `vendor/`
    ([`README.md:76-79`](../README.md#L76-L79)). [`plant/export_model.py:24-26`](../test2-freestanding-mujoco/plant/export_model.py#L24-L26)
    points `h2_build` at a vendor folder outside the repository, so it needs that line changed before it runs from a
    clone.

## Threats to validity

**One run per cell.** Every cell in the README tables is one run, except Harness 2 pick with two. Both plants seed
their noise generator with 0 ([test 1 `sim/server.py:308`](../test1-arms-isaaclab/sim/server.py#L308),
[test 2 `plant/server.py:98`](../test2-freestanding-mujoco/plant/server.py#L98)), but the noise a run sees depends on
how many observations were taken before, and the model's own sampling is not seeded. A single pass or fail says little
about the pass rate.

**Model comparisons are confounded.** In test 1 the three models ran through different wrappers (Claude Code, Codex,
`agy` and later a plain Vertex call) and, between v1 and v2, both the prompt and the harness style changed. In test 2
Opus and Fable never ran in the same setup, and Opus ran at effort `xhigh` while Fable ran at `high` (`model` in each
`run.json`). The test 1 cube runs with Opus are two v1 turn-based runs, one v2 continuous run and one whole-hand
run, and all four passed. The README's "3 of 3" leaves out the whole-hand run and mixes two prompt versions and two
harness styles.

**The bare carry pass is a throw.** The referee only checks that the cube ends in the bin and the robot is upright. The
bare carry run threw the cube from where the robot started (see [Referee](#referee-1)). Under a referee that required
carrying, it would fail.

**The code changed under runs.**

- Test 1: the SDK on the controller changed while three v1 runs were in progress, which inflated their timing
  ([test 1 README](../test1-arms-isaaclab/README.md#benchmark-caveat-03112026)). The repo's SDK is the later
  version. The v1 runs before the change had no watchdog at all, and the watchdog text in `opus-5.5-xhigh-2` turn 8
  says "noisy by about 5 mm, so changes under about 12 mm can be noise", while the published SDK says 2 mm and 6 mm
  ([`controller/robot_sdk.py:191`](../test1-arms-isaaclab/controller/robot_sdk.py#L191)). Running v1 with the
  published code is not the same experiment.
- Test 2: `runs/20261115-211818-h2-carry-fable-1/run.json` has the note "stopped at call 25 to restart on the fixed
  harness (reach path, open hand)". The pick and walk runs started in the same minute used the earlier Harness 2: in
  `h2-pick-fable-1` the cube finder's output has no `surface_z` key, which the published
  [`harness2/h2.py:1062`](../test2-freestanding-mujoco/harness2/h2.py#L1062) returns. The furniture-contact fields
  appear only in the last two runs' referee blocks, so the plant and `run.py` also changed during the session.
- No run records the commit, the SDK version or the plant's launch flags.

**Prompts were tuned on earlier runs.** The v2 lessons come from earlier attempts at the same task. The bed prompt's
gripping facts come from a test in the same scene. Test 2 was run only with Claude models through Claude Code, and the
harness skills were developed against the same three scenarios. How the prompts and harnesses would do with other
models is untested.

**The referees are simple on purpose.** Test 1 checks one number twice. Test 2 checks end states, plus the hold time
for pick. See the "does not check" lists above.

**Another model is in the loop.** Jev watches moves by default in test 1 and every skill in Harness 2, and can stop
them. In test 1 its answers are in each step's `events`. In test 2 the Jev proxy writes its log on the controller
machine ([`controller/jev_proxy.py:20`](../test2-freestanding-mujoco/controller/jev_proxy.py#L20),
[`controller/jev_proxy.py:62-63`](../test2-freestanding-mujoco/controller/jev_proxy.py#L62-L63)), and that log is not
in the repo. Jev's model version is not recorded anywhere. Results with Jev are not results of the planning model
alone.

**Operator decisions.** Some `run.json` files were annotated by hand after the run: statuses starting with `aborted:`
in four test 1 runs (`gemini-4-argon-high-1`, `-1r`, `cover-off-1`, `cover-off-2`), and `stopped_by_operator` plus a
`note` field in `h2-carry-fable-1`. No code writes these values. The README summary leaves out the aborted and stopped
runs, the test 1 whole-hand run (a pass) and the fourth duvet run.

**Shared machines.** All test 2 runs list the same `pod`, and several started within seconds of each other. Parallel
runs compete for CPU, which affects execution wall time but not robot time. The sandbox does not stop one run's
program from reaching another run's robot (see [SECURITY.md](../SECURITY.md)); the published programs show no sign
of it.

**Simulation to reality.**

- Joint angles, velocities, torques, the IMU and touch are exact in both tests
  ([test 1 `sim/server.py:341-361`](../test1-arms-isaaclab/sim/server.py#L341-L361),
  [test 2 `plant/server.py:222-237`](../test2-freestanding-mujoco/plant/server.py#L222-L237)).
- Test 1 "vision" is the true position plus noise, not a camera. Test 2 renders a clean synthetic image with exact
  depth.
- Physics waits while the model thinks. A real robot keeps moving, a held object keeps slipping, and a falling robot
  keeps falling.
- In test 1 the pelvis is fixed, and in the duvet scene `walk_to` moves the base along a smooth path with no legs
  involved ([`sim/server.py:457-499`](../test1-arms-isaaclab/sim/server.py#L457-L499)).
- The walking policy reads exact simulator state ([`plant/walk/walker.py:135-153`](../test2-freestanding-mujoco/plant/walk/walker.py#L135-L153)).
- Motors are ideal PD loops with a torque clip; a joint without a force range in the model gets 5 Nm
  ([`plant/server.py:79-80`](../test2-freestanding-mujoco/plant/server.py#L79-L80)). There is no motor latency,
  backlash or heating.
- The cube is a rigid box, and contact is MuJoCo's soft contact with extra no-slip iterations
  ([`plant/server.py:64`](../test2-freestanding-mujoco/plant/server.py#L64)).

**Thinking time is not model compute.** It was measured through subscription CLIs over the network and includes
rate-limit waits (the test 2 transcripts contain `rate_limit_event` lines). The test 1 README's "36x faster within a
year" is a projection, not a measurement.

## Reproducibility gaps

- The `.mjb` scenes are not in the repo, and `plant/export_model.py` needs a path change to build them (item 14 above).
- The walking policy's training code and the files `policy_spec.json` mentions (`verify.py`, `h2plus_train.xml`) are
  not in the repo.
- The generator for `pinch_table.json` is not in the repo.
- Test 1 loads the robot USD from a pinned Unitree commit
  ([`sim/server.py:57-60`](../test1-arms-isaaclab/sim/server.py#L57-L60)) and Isaac Lab from a pinned commit
  ([`pod/setup.sh:4`](../test1-arms-isaaclab/pod/setup.sh#L4)). Test 2 pins MuJoCo and numpy but not SciPy, Pillow,
  OpenCV or onnxruntime ([`pod/setup.sh:10-14`](../test2-freestanding-mujoco/pod/setup.sh#L10-L14)).
- The plant launch flags (test 1 `--vision_noise_m`, `--hand_start`) and the controller flags (`--notes`, `--images`)
  are not stored with the runs.
