# Methodology

This page describes what the two tests actually do, read from the code in this repository. Each statement about
behaviour links to the code where you can check it. Where the README or a prompt says something the code does not
do, the difference is listed under [Where the README or a prompt disagrees with the code](#where-the-readme-or-a-prompt-disagrees-with-the-code).

Everything here is simulation. Most cells in the README tables are a single run.

Contents:

- [Which code made which runs](#which-code-made-which-runs)
- [Test 1: arms and hands, pelvis fixed](#test-1-arms-and-hands-pelvis-fixed)
- [Test 2: free-standing robot](#test-2-free-standing-robot)
- [Timing numbers](#timing-numbers)
- [What is hand-written and what is trained](#what-is-hand-written-and-what-is-trained)
- [What the model is told beyond the task](#what-the-model-is-told-beyond-the-task)
- [Where the README or a prompt disagrees with the code](#where-the-readme-or-a-prompt-disagrees-with-the-code)
- [Threats to validity](#threats-to-validity)
- [Reproducibility gaps](#reproducibility-gaps)

## Which code made which runs

The code has changed since the published runs were made, so this page keeps two things apart: how the published
runs were produced, which you need to check one of them, and how the code behaves now, which you need to run it.

- **Links into the repository** (for example [`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py#L16 "ROBOT_TIME_S = {"))
  describe the current code.
- **Links marked 0.1.0** point at commit `7cc977f`, the first release, and describe the code the published test 1
  runs and the November test 2 runs (Opus 5.5 and Fable 5.2) were made with. That is the version from the end of
  each session; some of it changed while those runs were in progress (see [Threats to validity](#threats-to-validity)).
- **The December test 2 runs** (GPT-6.3 Astra through Codex, `*-astra63-carry-*`) were made with session code that
  is not in the history in the form that ran. The Codex adapter was first committed in `b067eb8`, but that commit's
  `run.py` already writes an `adapter` field and runs the referee after a failed session, and the Astra `run.json`
  files have no `adapter` field and the two interrupted runs have no referee block. Their `run.json` fields match the
  0.1.0 plant: no seed, no per-tick measurements for the strict verdict.
- **Runs made with the current code** record what they were made with in a `provenance` block in `run.json`
  ([run-format.md](run-format.md#runjson-provenance)). No published run has one.

Test 1's code has not changed since 0.1.0, so for test 1 the two are the same.

Every code link carries, as its link title, the text it is about. `tools/doc_links.py` and
`tests/test_doc_links.py` check on every change that this text is still on the first line of the linked range, both in
the current code and at 0.1.0. When code moves, `python3 tools/doc_links.py --fix` moves the links whose text moved.

## Test 1: arms and hands, pelvis fixed

### The simulated robot and scene

- Isaac Lab with the Newton MuJoCo Warp solver. For the cube scene the physics step is 1/400 s with one physics step
  per control step ([`sim/server.py:62-69`](../test1-arms-isaaclab/sim/server.py#L62-L69 "PHYSICS_DT = 1.0 / 400.0"),
  [`sim/server.py:597-600`](../test1-arms-isaaclab/sim/server.py#L597-L600 "def physics_cfg():")). The duvet scene uses 1/960 s with 16
  substeps per control step and the VBD cloth solver
  ([`sim/server.py:65-68`](../test1-arms-isaaclab/sim/server.py#L65-L68 'if args_cli.scene == "bed": # cloth needs VBD at'),
  [`sim/server.py:601-617`](../test1-arms-isaaclab/sim/server.py#L601-L617 "from isaaclab_newton.physics import ( # noqa:")).
- The pelvis cannot move: the root link is fixed and the pelvis body is kinematic
  ([`sim/server.py:144-146`](../test1-arms-isaaclab/sim/server.py#L144-L146 "fix_root_link=True,")). It stands at (-0.80, 0, 0.93)
  ([`sim/server.py:71`](../test1-arms-isaaclab/sim/server.py#L71 "PELVIS_POS = (-0.80, 0.0, 0.9297120821774005)")).
- Table top at z = 1.0352, 0.48 m by 0.84 m. The cube is 5 cm and 80 g and starts at (-0.06, -0.15), 2 mm above the
  table ([`sim/server.py:72-76`](../test1-arms-isaaclab/sim/server.py#L72-L76 "TABLE_TOP_Z = 1.0352"),
  [`sim/server.py:182-192`](../test1-arms-isaaclab/sim/server.py#L182-L192 "cube = RigidObjectCfg(")).
- Joint PD gains: 3000/100 for legs, waist, head, shoulders and elbows, 300/10 for wrists, 10/0.2 for fingers
  ([`sim/server.py:152-168`](../test1-arms-isaaclab/sim/server.py#L152-L168 "actuators={")). Targets outside the joint limits are
  clipped ([`sim/server.py:540-542`](../test1-arms-isaaclab/sim/server.py#L540-L542 "for name, value in targets.items():")).
- The fingers start in NVIDIA's open pinch pose. The flag `--hand_start relaxed` starts them in a relaxed open hand
  instead ([`sim/server.py:35-36`](../test1-arms-isaaclab/sim/server.py#L35-L36 'parser.add_argument("--hand_start",'),
  [`sim/server.py:79-104`](../test1-arms-isaaclab/sim/server.py#L79-L104 "FINGERS_START = {")).
- "Vision" is the true cube position plus Gaussian noise. The standard deviation per axis is the launch flag
  `--vision_noise_m`, default 0.005 m ([`sim/server.py:32`](../test1-arms-isaaclab/sim/server.py#L32 'parser.add_argument("--vision_noise_m",'),
  [`sim/server.py:379-384`](../test1-arms-isaaclab/sim/server.py#L379-L384 "def _perceived(self) -> dict:")). The noise generator is seeded with 0
  when the plant starts ([`sim/server.py:308`](../test1-arms-isaaclab/sim/server.py#L308 "self.rng = np.random.default_rng(0)")). The model gets no camera
  image.
- Every observation includes the contact force on each right fingertip pad and the right palm as
  `right_hand_touch_N`, and the finger tracking lag as `right_finger_lag_rad`
  ([`sim/server.py:341-361`](../test1-arms-isaaclab/sim/server.py#L341-L361 "def obs(self) -> dict:"),
  [`sim/server.py:363-374`](../test1-arms-isaaclab/sim/server.py#L363-L374 "def _touch(self) -> dict | None:")). Joint angles and link positions are
  exact; no noise is added to them.

### Two ways the model was run

Turn-based runs ([`controller/run_episode.py`](../test1-arms-isaaclab/controller/run_episode.py)) are the version 1
runs: run ids ending in `-1`, `-2`, `-1r` and `-1v`. Continuous runs
([`controller/run_harness.py`](../test1-arms-isaaclab/controller/run_harness.py)) are the `-h1`, `-fullhand-1` and
`-cover-off-N` runs. `run.json` of a continuous run has `"harness": "continuous"`.

**Turn-based.** The model has no tools. Each turn the controller builds a new prompt and asks for one reply.

- The prompt is the task, "This is turn N of at most M", the last six earlier turns (code plus the last 3000
  characters of each output) and the latest observation
  ([`controller/run_episode.py:45-54`](../test1-arms-isaaclab/controller/run_episode.py#L45-L54 "def build_prompt(task: str, steps: list[dict],")). The observation in
  the prompt leaves out the leg joints and some fields such as touch
  ([`controller/run_episode.py:38-42`](../test1-arms-isaaclab/controller/run_episode.py#L38-L42 "def compact_obs(obs: dict) -> dict:")). The program can
  still read them with `robot.observe()`.
- The backends are `claude -p --tools ""`, `codex exec -s read-only`, `agy --mode plan --sandbox` and a plain Vertex AI
  `generateContent` call, all started in an empty temporary folder
  ([`controller/run_episode.py:57`](../test1-arms-isaaclab/controller/run_episode.py#L57 'EMPTY = Path(os.environ.get("TMPDIR", "/tmp")) /'),
  [`controller/run_episode.py:91-151`](../test1-arms-isaaclab/controller/run_episode.py#L91-L151 "def ask_llm(system: str, prompt: str, llm: str)")).
- The last fenced Python block in the reply is the program
  ([`controller/run_episode.py:154-157`](../test1-arms-isaaclab/controller/run_episode.py#L154-L157 "def extract_code(text: str) -> str | None:")). A reply without
  one is asked again, up to three attempts; after that the run stops with step status `no_code`
  ([`controller/run_episode.py:198-210`](../test1-arms-isaaclab/controller/run_episode.py#L198-L210 "for attempt in range(3): # a hung or failed CLI")).
- The turn limit defaults to 12 ([`controller/run_episode.py:172`](../test1-arms-isaaclab/controller/run_episode.py#L172 'ap.add_argument("--max-steps", type=int,')).
  [`controller/bench.py`](../test1-arms-isaaclab/controller/bench.py) ran every lane with 20
  ([`controller/bench.py:30`](../test1-arms-isaaclab/controller/bench.py#L30 'ap.add_argument("--max-steps", type=int,'),
  [`controller/bench.py:39-41`](../test1-arms-isaaclab/controller/bench.py#L39-L41 'cmd = [str(ROOT / ".venv" / "bin" / "python"),')).

**Continuous.** One agent session per run, acting only through the tool `run_robot_code(code, note)`.

- Claude Code gets an MCP server with that one tool and no other tools
  ([`controller/run_harness.py:74-92`](../test1-arms-isaaclab/controller/run_harness.py#L74-L92 'if backend == "claude":')). Codex gets the same
  MCP server in a read-only sandbox ([`controller/run_harness.py:93-106`](../test1-arms-isaaclab/controller/run_harness.py#L93-L106 'elif backend == "codex":')).
  Gemini on Vertex gets it as a function declaration
  ([`controller/run_harness.py:107-133`](../test1-arms-isaaclab/controller/run_harness.py#L107-L133 'elif backend == "vertex":')).
- The first user message is `Task: <task>` and "Start by observing the robot with run_robot_code.", plus the text of
  an optional `--notes` file and optional `--images`
  ([`controller/run_harness.py:37-39`](../test1-arms-isaaclab/controller/run_harness.py#L37-L39 'ap.add_argument("--notes", default=None,'),
  [`controller/run_harness.py:69-82`](../test1-arms-isaaclab/controller/run_harness.py#L69-L82 'user_msg = f"Task: {args.task}\n\nStart by')). The system prompt is
  the file given with `--system`, default `prompts/system_v2.md`
  ([`controller/run_harness.py:34`](../test1-arms-isaaclab/controller/run_harness.py#L34 'ap.add_argument("--system", default=str(ROOT /')).
- The tool description is in [`controller/harness_core.py:22-26`](../test1-arms-isaaclab/controller/harness_core.py#L22-L26 "TOOL_DESCRIPTION = (").
  The tool returns everything the program printed. Standard error (its last 3000 characters) is added only when the
  program exits with an error ([`controller/harness_core.py:77`](../test1-arms-isaaclab/controller/harness_core.py#L77 'output = (proc.stdout + ("\n[stderr]\n" +')).
  Output over 8000 characters is cut to the first 2000 and the last 6000
  ([`controller/harness_core.py:102-104`](../test1-arms-isaaclab/controller/harness_core.py#L102-L104 "if len(output) > 8000:")).
- The call budget is `--max-calls`, default 40, and 0 means no limit
  ([`controller/run_harness.py:36`](../test1-arms-isaaclab/controller/run_harness.py#L36 'ap.add_argument("--max-calls", type=int,'),
  [`controller/run_harness.py:63`](../test1-arms-isaaclab/controller/run_harness.py#L63 '"started": time.time(), "max_calls":')). The call after the last
  allowed one returns "Tool-call budget used up" and sets the status to `out_of_steps`
  ([`controller/harness_core.py:60-63`](../test1-arms-isaaclab/controller/harness_core.py#L60-L63 'n = len(state["steps"]) + 1')). After a program
  prints `TASK_COMPLETE` or `TASK_FAILED`, further calls are refused
  ([`controller/harness_core.py:58-59`](../test1-arms-isaaclab/controller/harness_core.py#L58-L59 'if state.get("status") in ("complete", "failed"):'),
  [`controller/harness_core.py:95-98`](../test1-arms-isaaclab/controller/harness_core.py#L95-L98 'if "TASK_COMPLETE" in output:')).
- Session time limits: 6 hours for Claude Code, 4 hours for Codex
  ([`controller/run_harness.py:91-92`](../test1-arms-isaaclab/controller/run_harness.py#L91-L92 "subprocess.run(cmd, input=first, text=True,"),
  [`controller/run_harness.py:105-106`](../test1-arms-isaaclab/controller/run_harness.py#L105-L106 "subprocess.run(cmd,")).

### What a program can do

- Every program starts with a preamble that imports the SDK
  ([`controller/run_episode.py:27-28`](../test1-arms-isaaclab/controller/run_episode.py#L27-L28 'PREAMBLE = ("from robot_sdk import robot, kin,'),
  [`controller/harness_core.py:19-21`](../test1-arms-isaaclab/controller/harness_core.py#L19-L21 'PREAMBLE = ("from robot_sdk import robot, kin,')).
- The SDK offers `robot.observe()`, `robot.move_joints()`, `robot.walk_to()` (documented only in the duvet prompt), the
  kinematic model `kin` (numpy FK and damped least-squares position IK), `jev.ask()`, `log()` and right-hand geometry
  helpers ([`controller/robot_sdk.py:75-145`](../test1-arms-isaaclab/controller/robot_sdk.py#L75-L145 "class Robot:"),
  [`controller/kin.py:43-102`](../test1-arms-isaaclab/controller/kin.py#L43-L102 "class Kinematics:"),
  [`controller/robot_sdk.py:276-304`](../test1-arms-isaaclab/controller/robot_sdk.py#L276-L304 'PAD_POINT = {"thumb": (0.020, 0.0078, 0.0),')).
- The prompts allow `robot_sdk`, numpy and the standard library, and forbid importing the simulator or calling the
  HTTP API ([`prompts/system.md`](../test1-arms-isaaclab/prompts/system.md "The robot SDK (the only robot import allowed)"),
  [`prompts/system.md`](../test1-arms-isaaclab/prompts/system.md "never call the HTTP API directly"),
  [`prompts/system_v2.md`](../test1-arms-isaaclab/prompts/system_v2.md "never call the HTTP API directly")). Nothing enforces this. The program
  is an ordinary subprocess on the controller machine, using the controller's Python environment and a copy of the
  operator's environment variables ([`controller/run_episode.py:215-220`](../test1-arms-isaaclab/controller/run_episode.py#L215-L220 "t0 = time.time()"),
  [`controller/harness_core.py:73-76`](../test1-arms-isaaclab/controller/harness_core.py#L73-L76 "env = dict(os.environ, PYTHONPATH=str(ROOT /")). It can reach every
  plant endpoint, including `/truth` and `/reset`
  ([`sim/server.py:562-583`](../test1-arms-isaaclab/sim/server.py#L562-L583 "def handle(self, job: Job) -> dict:")). No published program does: searching
  every `step-*/code.py` in `test1-arms-isaaclab/runs` for `truth`, `urllib`, `requests`, `/reset` and `18765` finds
  nothing.
- Wall-time limit per program: 1800 s in turn-based runs, 3600 s in continuous runs
  ([`controller/run_episode.py:219-223`](../test1-arms-isaaclab/controller/run_episode.py#L219-L223 "proc = subprocess.run([str(PY)"),
  [`controller/harness_core.py:75-79`](../test1-arms-isaaclab/controller/harness_core.py#L75-L79 "proc = subprocess.run([str(PY)")). There is no limit
  on robot time per program.
- A run is marked complete or failed when a program's output contains the string `TASK_COMPLETE` or `TASK_FAILED`
  ([`controller/run_episode.py:235-237`](../test1-arms-isaaclab/controller/run_episode.py#L235-L237 'if "TASK_COMPLETE" in output or "TASK_FAILED" in'),
  [`controller/harness_core.py:95-98`](../test1-arms-isaaclab/controller/harness_core.py#L95-L98 'if "TASK_COMPLETE" in output:')). That ends the
  model's turn. It does not decide pass or fail.

### Physics is frozen while the model thinks

- The plant's main loop takes one request at a time from a queue. When there is none it only renders the viewer
  ([`sim/server.py:685-692`](../test1-arms-isaaclab/sim/server.py#L685-L692 "while sim.is_running():")).
- Physics steps only inside `act`, `walk` and `reset`
  ([`sim/server.py:548-559`](../test1-arms-isaaclab/sim/server.py#L548-L559 "for k in range(k0 + 1, k1 + 1):"),
  [`sim/server.py:484-498`](../test1-arms-isaaclab/sim/server.py#L484-L498 "for k in range(1, steps + 1):"),
  [`sim/server.py:519`](../test1-arms-isaaclab/sim/server.py#L519 'return self.act({"targets": {}, "duration": 0.5})')). `obs`, `truth`, `model` and `info` read state
  without stepping.
- A watched move is sent as slices of one motion. The first slice fixes start and goal, later slices continue the
  same cosine profile ([`sim/server.py:521-550`](../test1-arms-isaaclab/sim/server.py#L521-L550 "def act(self, payload: dict) -> dict:")). Between slices the
  SDK asks Jev, and physics waits for the answer.

### The Jev watchdog

- `move_joints` has `watch=True` by default
  ([`controller/robot_sdk.py:98-99`](../test1-arms-isaaclab/controller/robot_sdk.py#L98-L99 "def move_joints(self, targets: dict[str, float],")). Unless `watch=False`
  or the move is shorter than 0.3 s ([`controller/robot_sdk.py:112`](../test1-arms-isaaclab/controller/robot_sdk.py#L112 "if not watch or duration < 0.3:")),
  it runs in `max(2, round(duration / 0.2))` slices
  ([`controller/robot_sdk.py:122`](../test1-arms-isaaclab/controller/robot_sdk.py#L122 "n = max(2, round(duration / 0.2))")). After every slice but the
  last, Jev gets the stop question and a dict of facts, and the move stops if P(stop) > 0.6
  ([`controller/robot_sdk.py:125-136`](../test1-arms-isaaclab/controller/robot_sdk.py#L125-L136 "for i in range(n):"),
  [`controller/robot_sdk.py:248-254`](../test1-arms-isaaclab/controller/robot_sdk.py#L248-L254 "STOP_QUESTION = (")).
- The facts are computed from the noisy vision reading
  ([`controller/robot_sdk.py:151-157`](../test1-arms-isaaclab/controller/robot_sdk.py#L151-L157 "def _cube_avg(obs: dict, extra: int = 0) ->"),
  [`controller/robot_sdk.py:160-192`](../test1-arms-isaaclab/controller/robot_sdk.py#L160-L192 "def watch_state(before: dict, now: dict, intent:")).
- Jev is a call to the TypeSafe API with a key from `TYPESAFE_API_KEY` or the macOS keychain
  ([`controller/robot_sdk.py:201-209`](../test1-arms-isaaclab/controller/robot_sdk.py#L201-L209 "def _c(self):")). Without a key, a
  watched move raises an error.

### Referee

**Cube task** ([`controller/run_episode.py:242-249`](../test1-arms-isaaclab/controller/run_episode.py#L242-L249 "# Referee (ground truth, independent of what the"),
[`controller/run_harness.py:151-163`](../test1-arms-isaaclab/controller/run_harness.py#L151-L163 "# Referee: true cube height now and after the")):

1. When the model has stopped, read the true height of the cube's bottom above the table: cube centre z minus 0.025
   minus 1.0352 ([`sim/server.py:446-455`](../test1-arms-isaaclab/sim/server.py#L446-L455 "def truth(self) -> dict:")).
2. Let the robot hold its current targets for 2.0 s of robot time and read it again.
3. Pass if both readings are at least 0.10 m.

That is the whole check. It does not look at what supports the cube or whether the model claimed success
(`ai_claimed_complete` is recorded separately). Continuous runs also record the touch forces at the end and the parts
pressing with more than 0.2 N, but these do not change the verdict
([`controller/run_harness.py:153`](../test1-arms-isaaclab/controller/run_harness.py#L153 'touch_end = (http("/obs").get("right_hand_touch_N"'),
[`controller/run_harness.py:160-162`](../test1-arms-isaaclab/controller/run_harness.py#L160-L162 'data["referee"] = {"lift_end_m": before,')).

**Duvet task** ([`controller/run_harness.py:137-149`](../test1-arms-isaaclab/controller/run_harness.py#L137-L149 'if args.referee == "cover_off":')):
pass if `cover_on_duvet < 0.10` and the duvet's centre is higher than 0.45 m. `cover_on_duvet` is the share of every
third duvet particle that has cover cloth both above and below it within 4 cm sideways
([`sim/bed.py:225-239`](../test1-arms-isaaclab/sim/bed.py#L225-L239 "def cover_on_duvet(q: np.ndarray, ranges: dict)")). After every call the harness keeps the lowest
value seen as `min_cover_on_duvet` ([`controller/harness_core.py:93-94`](../test1-arms-isaaclab/controller/harness_core.py#L93-L94 'if "cover_on_duvet" in truth:')).
None of the four published duvet runs has a `referee` block. `cover-off-4` also started on the simulator `cover-off-3`
was still using, so the last 3 turns of `cover-off-3` and the first 4 of `cover-off-4` did not run on a clean scene
(see [Threats to validity](#threats-to-validity)).

### Resets and falls

- A run starts with `POST /reset`: robot, targets and cube go back to the start, then 0.5 s of settling
  ([`controller/run_harness.py:59`](../test1-arms-isaaclab/controller/run_harness.py#L59 'http("/reset", {})'),
  [`controller/run_episode.py:186`](../test1-arms-isaaclab/controller/run_episode.py#L186 'obs = http("/reset", {}) if args.reset else') with `--reset`, which
  `bench.py` always passes; [`sim/server.py:501-519`](../test1-arms-isaaclab/sim/server.py#L501-L519 "def reset(self) -> dict:")).
- Reset does not set the robot clock back to zero, so `sim_time` at the start of a run is whatever the plant had
  accumulated before.
- The SDK has no reset, so the model cannot reset during a run. There are no falls: the pelvis is fixed.

## Test 2: free-standing robot

### The simulated robot and scene

- MuJoCo 4.0.1 on CPU ([`pod/setup.sh:9-10`](../test2-freestanding-mujoco/pod/setup.sh#L9-L10 "[ -d /srv/plantenv ] || uv venv")). One tick is 20 ms,
  ten physics steps of 2 ms ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L8 "Physics advances only on"),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L34 "TICK = 0.02"),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L69 "self.sub = int(round(TICK / m.opt.timestep))"),
  [`plant/export_model.py`](../test2-freestanding-mujoco/plant/export_model.py#L104 "spec.option.timestep = 0.002")). The plant sets
  `noslip_iterations = 4` so a held object does not creep out of a firm grip
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L65 "self.m.opt.noslip_iterations = 4")).
- Scene: table top at z = 1.00 spanning x 0.30 to 0.90 and y -0.45 to 0.45; a 5 cm, 80 g cube at (0.40, -0.17); a
  bin 0.40 m square with its floor at 0.80 m and 0.10 m walls, centred at (0, 1.30)
  ([`plant/export_model.py`](../test2-freestanding-mujoco/plant/export_model.py#L28-L32 "TABLE_Z = 1.00"),
  [`plant/export_model.py`](../test2-freestanding-mujoco/plant/export_model.py#L49-L61 'tb = wb.add_body(name="table"')).
- The pelvis starts at x = 0 for pick and carry and at x = -1.0 for walk and stand
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L36 'SCENARIOS = {"pick": {"base_x": 0.0}'),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L127 'd.qpos[0] += SCENARIOS[self.scenario]["base_x"]')).
- Sensors ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L299-L345 "def obs(self):")): joint position,
  velocity and torque, pelvis IMU, sole force and centre of pressure, normal force on each fingertip pad, and odometry.
  Odometry is the true pelvis position with 5 mm Gaussian noise on x and y and 0.004 rad on yaw
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L342-L344 '"odometry": {"x": round(')). Joint, IMU and touch
  readings are exact.
- The noise generator takes its seed from `--seed`, default 0
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L98 "self.rng = np.random.default_rng(seed)")), and
  `run.py` and `run_scripted.py` pass it on and record it ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L41 'ap.add_argument("--seed"')).
  Every published run used 0, which 0.1.0 hard-coded
  ([0.1.0: `plant/server.py:98`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/plant/server.py#L98 "self.rng = np.random.default_rng(0)")). The odometry noise
  is the only random number the plant draws.
- The cube's position is not in the observation. The only way to find it is the head camera: 480 x 640 RGB and depth
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L365-L378 "def camera(self):")).

### How the model is run

- One agent session per run, started by an adapter that `run.py` picks from the model name: names starting with
  `gpt-` go to Codex, `openai-compat:` to an OpenAI-compatible server, everything else to Claude Code
  ([`controller/adapters/__init__.py`](../test2-freestanding-mujoco/controller/adapters/__init__.py#L46 'ADAPTERS = ("codex", "openai_compat", "claude_code")'),
  [`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L44 "adapter = for_model(a.model)")).
  [adding-a-model.md](adding-a-model.md) describes the three.
- Claude Code (every Opus and Fable run): `claude -p` with the prompt file as its system prompt, one MCP tool, no other
  tools, no settings files, in an empty temporary folder, with `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` removed
  ([`controller/adapters/claude_code.py`](../test2-freestanding-mujoco/controller/adapters/claude_code.py#L23-L38 "def run(s: Session) -> None:")).
  The published runs used the same command, then written out in `run.py`
  ([0.1.0: `controller/run.py:61-66`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/controller/run.py#L61-L66 "env = {k: v for k, v in os.environ.items()")).
- Codex (the December Astra runs): `codex exec` has no system prompt option, so the model gets one message: a one-line
  preamble, the prompt file, a `---` line and the task
  ([`controller/adapters/codex.py`](../test2-freestanding-mujoco/controller/adapters/codex.py#L44 'PREAMBLE = "Use only the supplied robot interface.'),
  [`controller/adapters/codex.py`](../test2-freestanding-mujoco/controller/adapters/codex.py#L49-L51 "def build_prompt(system_prompt: str")).
  The adapter also checks Codex's own session record for the model and effort that actually ran
  ([`controller/adapters/codex.py`](../test2-freestanding-mujoco/controller/adapters/codex.py#L113 "def verify(transcript: Path, model: str, effort: str)")).
- The OpenAI-compatible adapter runs the tool loop itself over HTTP. No published run used it.
- Defaults: model `opus`, effort `xhigh` ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L36 'ap.add_argument("--model", default="opus"')).
  The published runs record `opus:xhigh`, `claude-fable-5-2:high` and `gpt-6.3-astra:<level>` in `model`.
- System prompt: `prompts/<setup>.md` ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L49 'system = (ROOT / "prompts" / f"{a.cond}.md").read_text()')).
  First user message: `Task: <task>` and "Start by observing the robot with run_robot_code."
  ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L51 'user_msg = f"Task: {TASKS[a.scenario]}')). The task texts are
  in [`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L25-L34 "TASKS = {").
- Each tool call goes through `run_robot_code` in `core.py`, which records the step and runs the program through
  `plant/exec_code.py`, over SSH on a pod ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L148 "def run_robot_code(run_dir: Path")).
  The tool returns the printed output, cut to the first 2500 and last 6000 characters when it is over 9000, followed
  by `[call n of 60; k left]`, plus up to four PNG images
  ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L194-L197 "if len(output) > 9000:"),
  [`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L89 'for f in sorted(attach.glob("*.png"))[:4]:')).
- Limits: 60 calls ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L39 'ap.add_argument("--max-calls", type=int, default=60)'),
  [`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L156-L158 'if n > state["max_calls"]:')); a 3-hour session
  ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L40 'ap.add_argument("--timeout-h", type=float, default=3.0)')); 900 s of wall
  time per program in every setup; and per program 180 s of robot time in bare and 300 s in the two harness setups
  ([`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py#L16-L17 "ROBOT_TIME_S = {")). `exec_code.py` sends
  the robot-time budget to the plant before every program
  ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L59 'op(name, {"op": "budget", "seconds": rule["robot_time_s"]')),
  and once it is used up the next `step` returns an error
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L455-L456 "if self.budget <= 0:")). **Published runs:**
  300 s of robot time in every setup, bare included
  ([0.1.0: `plant/exec_code.py:22`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/plant/exec_code.py#L22 "BUDGET, WALL = 300.0, 900")). No published bare
  program used more than 49.84 s, so none would have been stopped by the 180 s.
- If the session ends with an error, `run.py` records it as `session_error` and still runs the referee
  ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L64-L68 "session_error = None")). **Published
  runs:** the November runs ended normally. The two interrupted Astra runs stopped at the error before the referee, so
  they have no verdict; their status `cancelled` and a `NOTE.md` were added by hand.
- The working folder `/srv/ai/<run id>` survives between programs
  ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L34 'work = (Path(LOCAL) / "ai" if LOCAL else Path("/srv/ai")) / run_id')).
  Both harnesses keep their state there in `.h2_state.pkl`
  ([`harness/h2.py:42`](../test2-freestanding-mujoco/harness/h2.py#L42 'STATE_FILE = Path(".h2_state.pkl")'),
  [`harness/h2.py:214-219`](../test2-freestanding-mujoco/harness/h2.py#L214-L219 "def _save(self):")).

### Local mode

`--pod local` runs the plant and the programs on your own computer instead of a pod
([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L167 'raw = _local().exec_program(state["name"]'),
[`plant/localplant.py`](../test2-freestanding-mujoco/plant/localplant.py#L12 "This is not a sandbox.")).
`controller/run_scripted.py` uses it to run hand-written programs without a model ([quickstart-local.md](quickstart-local.md)).
No published run was made this way. What differs from a pod:

- The programs run as you, with the Python you started the controller with unless `ROBOT_AI_PYTHON` names another,
  and with your network ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L69 'python = os.environ.get("ROBOT_AI_PYTHON", sys.executable)')).
  That Python has MuJoCo in every setup, bare included, and nothing keeps a program away from the operator socket or
  the scene model. A model run in local mode is not comparable with the published runs.
- `run_scripted.py` writes its run folders to `runs-local/`, but `run.py` writes into `runs/`, next to the published
  runs, whatever the pod ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L46 'run = ROOT / "runs" / run_id')).
- The trajectory dump goes into the run folder as `traj.npz` instead of `/srv/out/<run id>/` on the pod
  ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L120-L125 "def traj_path(pod_id: str")).
- Starting a local plant first stops any local plant with the same name
  ([`plant/localplant.py`](../test2-freestanding-mujoco/plant/localplant.py#L118-L125 'def start(name: str, scenario: str = "pick"')),
  and `run_scripted.py` always uses the name `scripted`
  ([`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L53 'name = "scripted"')), so two scripted
  runs at the same time stop each other's plant.
- Jev: `run_scripted.py` points the harness at an address where nothing listens, so Harness 2 carries on without Jev
  ([`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L47 'os.environ["JEV_PROXY"] = "http://127.0.0.1:9"')).

### What a program can import and read

On a pod:

- Programs run as the unprivileged user `ai` with a short, fixed environment
  ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L60-L62 'env = {"ROBOT_SOCK": os.path.join(RUN_DIR'),
  [`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L74-L77 'pypath = "/srv/sdk/bare" if cond == "bare"')).
- `PYTHONPATH` is `/srv/sdk/bare` in the bare setup and `/srv/sdk/<setup>:/srv/sdk/bare` otherwise. The Python
  environment for bare has numpy, scipy, Pillow and OpenCV; the one for the harness setups also has MuJoCo 4.0.1
  ([`pod/setup.sh:11-14`](../test2-freestanding-mujoco/pod/setup.sh#L11-L14 "[ -d /srv/aienv ] || uv venv")).
- Readable for the program: the SDK and harness copies, `kinematics.json` and `robot_only.mjb`
  ([`pod/install.sh:5-13`](../test2-freestanding-mujoco/pod/install.sh#L5-L13 "mkdir -p /srv/sdk/bare /srv/sdk/harness")). The
  project folder, with the plant, the scene and the run records, is closed with `chmod 700`
  ([`pod/install.sh:16-17`](../test2-freestanding-mujoco/pod/install.sh#L16-L17 "# the simulator, the scene model, operator tools")).
  The SDK and harness source is readable, and two harness runs printed it with `inspect.getsource`
  (`runs/20261115-194710-harness-pick-opus-1/step-003/code.py`,
  `runs/20261115-194715-harness-walk-opus-1/step-005/code.py`).
- `robot_only.mjb` is the robot alone on a floor plane with full dynamics
  ([`plant/export_model.py`](../test2-freestanding-mujoco/plant/export_model.py#L95-L114 "def build(scene=True):")). The
  harnesses load it with contacts switched off for kinematics, centre of mass and gravity torques
  ([`harness/h2.py:25-26`](../test2-freestanding-mujoco/harness/h2.py#L25-L26 "M = mujoco.MjModel.from_binary_path(")). In the harness setups, where
  MuJoCo is installed, a program could load the same file and simulate the robot standing on a floor. No published
  program imports `mujoco` itself or calls `mj_step`.

These pod scripts have not changed since 0.1.0.

### The three setups

[`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py#L1 "This file is the one place for these rules.") holds the per-setup rules,
and `tests/test_setups.py` fails if a prompt states other limits.

| Setup | Prompt | Imports | Robot time per program | What the code gives the model |
|---|---|---|---|---|
| Bare | [`prompts/bare.md`](../test2-freestanding-mujoco/prompts/bare.md) | `robot_sdk` | 180 s (published runs: 300 s) | Raw motor commands (position target, gains, feed-forward torque), sensors, head camera, `reset` ([`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L72-L152 "def observe(self) -> dict:")) |
| Harness 1 | [`prompts/harness.md`](../test2-freestanding-mujoco/prompts/harness.md) | `h2`, `jev` | 300 s | Hand-written balance controller, slow stepping, IK, pinch grasp, colour-and-depth cube finder ([`harness/h2.py:1-8`](../test2-freestanding-mujoco/harness/h2.py#L1-L8 "Hand-written harness for the H2 Plus")). Jev only when the program calls it |
| Harness 2 | [`prompts/harness2.md`](../test2-freestanding-mujoco/prompts/harness2.md) | `h2` | 300 s | Trained walking policy for the legs, hand-written servo and skills, Jev watching every skill ([`harness2/h2.py:1-10`](../test2-freestanding-mujoco/harness2/h2.py#L1-L10 "Harness v2 for the H2 Plus")) |

The bare SDK, which every setup has on its path, includes `robot.locomotion()`, the switch for the trained walking
policy ([`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L137-L147 "def locomotion(self, vx: float = 0.0")).
Only Harness 2 may use it ([`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py#L18 'WALKING_POLICY = {"harness2"}')).
With the budget, `exec_code.py` tells the plant whether the program's setup has the policy, over the operator socket
([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L474-L476 'if o == "budget":')), and the plant refuses a `step`
that would switch it on, before it applies anything in it
([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L423-L424 "if refused := step_refusal(r, self.walking_policy):")). The
program gets a `RobotError` that says so. **Published runs:** the plant ran the policy for any setup that asked
([0.1.0: `plant/server.py:320-329`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/plant/server.py#L320-L329 'if "loco" in r:')). No published bare or Harness 1
program called it. The bare prompt does not mention the call.

### Physics is frozen while the model thinks

- The plant advances time only on a `step` request, by `n` ticks
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L422-L459 'if o == "step":')). `obs`, `camera` and `info` do
  not step. The only background thread renders camera images on request
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L347-L363 "def _render_loop(self):")).
- The SDK's `step()` and `move_joints()` are the only calls that send `step`
  ([`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L113-L135 "def step(self, n: int = 1) -> dict:")). Between programs
  nothing sends it, as long as no program leaves a process behind (see [SECURITY.md](../SECURITY.md)).
- In Harness 2, Jev is asked every 20 ticks (0.4 s of robot time) during a watched skill, and a stop takes effect at
  the next check ([`harness2/h2.py:392-419`](../test2-freestanding-mujoco/harness2/h2.py#L392-L419 "def watch(self, phase, expect, extra=None):")).
  Robot time does not move while Jev answers, so this one-check delay is how the harness stands in for Jev's answer
  time. If Jev cannot be reached the skill carries on with P(stop) = 0
  ([`harness2/h2.py:414-417`](../test2-freestanding-mujoco/harness2/h2.py#L414-L417 "try:")).

### Falls and resets

- **Fall.** On any tick, if the robot is not already marked fallen and the pelvis is lower than 0.55 m or its up axis
  has a vertical component below 0.5, `falls` goes up by one and the first fall time is kept
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L164-L171 "z = d.xpos[self.pelvis][2]")). The mark stays until
  a reset ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L135 "self.fallen = False")), so one fall counts once
  however long the robot lies on the floor.
- **Reset.** `robot.reset()` sends `reset` on the robot socket
  ([`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L149-L152 "def reset(self) -> dict:")). The plant puts the robot
  standing at the scenario start, puts the cube back on the table, keeps the clock running and adds one to `resets`
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L119-L143 "def reset(self, scenario=None, count=True):"),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L462-L464 'if o == "reset":')). A reset during carry therefore
  also undoes any progress with the cube. It also clears the strict referee's measurements
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L211 "def strict_reset(self):")).
- A reset asked for before the pelvis crosses the fall thresholds counts as a reset and not as a fall. That is why the
  bare walk run has 22 resets and 1 fall.
- Each run gets a fresh plant process ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L55 "plant = start_robot(a.pod, name, a.scenario, seed=a.seed)"),
  [`pod/start_robot.sh`](../test2-freestanding-mujoco/pod/start_robot.sh#L8 "nohup /srv/plantenv/bin/python plant/server.py")), so counters
  and clock start at zero. The initial reset is not counted
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L116 "self.reset(scenario, count=False)")).

### Referee

The referee runs after the session ends, and its two verdicts are pure functions of the plant's ground truth in
[`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L52 "def referee_record(scenario: str")
([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L82 'data["referee"] = referee_record(')).

**The original verdict** (`referee.success`). This is the verdict every published run has, and `tests/test_referee.py`
replays it for every published run, so the rules below are the ones those runs were scored with
([0.1.0: `controller/run.py:81-89`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/controller/run.py#L81-L89 "upright = (not truth")).

- `upright` = not marked fallen, pelvis up-axis vertical component > 0.95 and pelvis height > 0.85 m
  ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L31-L33 "def is_upright(truth: dict) -> bool:")).
- **Pick** passes if `max_lift_hold_s >= 2.0`, `upright` and not leaning at the end
  ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L41 'ok = st.get("max_lift_hold_s", 0) >= PICK_MIN_HOLD_S')).
  `max_lift_hold_s` is the longest unbroken stretch of ticks with the cube's bottom at least 0.10 m above z = 1.00, the
  pelvis above 0.80 m and its up-axis component above 0.90
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L186-L190 "lift = float(d.xpos[self.cube][2]) - 0.025 - 1.00")).
- **Walk** passes if `upright`, |pelvis x| < 0.15 m, |pelvis y| < 0.20 m and not leaning
  ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L43-L44 'ok = (upright and abs(truth["pelvis"][0]) < WALK_MAX_ABS_X')).
- **Carry** passes if the cube is in the bin and the robot is `upright`
  ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L46 'ok = truth["cube_in_bin"] and upright')). In the
  bin means |x| < 0.19, |y - 1.30| < 0.19 and 0.78 < z < 0.95 for the cube centre
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L406 '"cube_in_bin": bool(abs(d.xpos[self.cube][0])')).
- **Stand** (no published runs) passes if `upright` and the robot never fell
  ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L48 'ok = upright and st["falls"] == 0')). The task
  also asks for the right hand above the head for 5 s
  ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L32-L33 '"stand": "Keep the robot standing')); nothing checks
  that.
- **Leaning** is any contact between a robot part other than the soles and the hands and anything outside the robot,
  floor and cube included ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L380-L396 "def leaning(self):")). The
  original verdict checks it only at the end.
- Recorded but not used for the original verdict: falls, resets, first fall time, highest cube lift, time with a hand
  on the furniture, which hand parts touched which furniture, and whether the model claimed success
  ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L62-L68 'record = {"success": ok,'),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L172-L185 "for i in range(d.ncon): # hands touching furniture")).

**The strict verdict** (`referee.strict`, pick, walk and carry). Added in #24 next to the original one,
which it never changes; a strict pass is always also an original pass
([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L130 "def strict_record(scenario: str")). It
needs measurements the plant takes on every tick since then
([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L223 "def strict_tick(self, ok):")):

- pick: the cube held at least 2 s by the right hand and touching nothing else, during the lift hold, with no leaning
  on any tick (`stats.max_hand_hold_s`);
- walk: at least 3 s of standing still at the end (pelvis under 0.05 m/s, each sole at least 73 N, no leaning) inside
  the target area;
- carry: the hand let go of the cube with its centre over the bin's 0.40 m footprint;
- Harness 2 only, because only its prompt asks for it: no hand contact with the table or bin.

Each rule says `null` when a measurement is missing. No published run was made with these measurements, so their
strict verdicts are re-scored from what they did record; [strict-referee.md](strict-referee.md) has the rules, where
each threshold comes from, and the re-score of every published run. Since `run.py` and `run_scripted.py` pass the
setup to the referee, the Harness 2 furniture rule applies to new runs.

What neither verdict checks:

- How high above the bin the cube was dropped, or how the cube was held (a pinch is measured, not required).
- The stand task's hand above the head.

What only the strict verdict checks, so published original passes may hide it:

- The walk task's "stand still on its own feet for at least 3 seconds"
  ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L28-L29 '"walk": "The robot stands about 1.3 m')).
- In pick, what holds the cube during the 2 s, and leaning during the hold.
- In carry, how the cube reached the bin. In the bare carry run the cube rose to 0.7542 m above the table top
  (`max_cube_lift_m`) while the pelvis ended at (-0.0068, -0.001), 1.3 m from the bin: the robot threw it
  (`runs/20261115-201514-bare-carry-opus-1/run.json`). Its strict verdict fails.
- Hand contact with furniture in Harness 2. The Fable carry pass had a hand on the furniture for 11.1 s
  (`hand_on_furniture_s` in `runs/20261115-214121-h2-carry-fable-2/run.json`), and three of the five Astra passes had
  some. Their strict verdicts fail.

## Timing numbers

| Number | Test 1 turn-based | Test 1 continuous | Test 2 |
|---|---|---|---|
| Wall time in the README | `finished - started` (there is no `last_tool_return`) | `last_tool_return - started` | `last_tool_return - started` |
| Thinking time | sum of `llm_wall_s`: duration of the model CLI call that produced the turn ([`run_episode.py:96`](../test1-arms-isaaclab/controller/run_episode.py#L96 "t0 = time.time()"), [`run_episode.py:150`](../test1-arms-isaaclab/controller/run_episode.py#L150 'meta["llm_wall_s"] = round(time.time() - t0, 1)')) | sum of `llm_wall_s`: time from the previous tool return (or the run start) to this tool call ([`harness_core.py:64`](../test1-arms-isaaclab/controller/harness_core.py#L64 'last = state.get("last_tool_return", state["started"])'), [`harness_core.py:69`](../test1-arms-isaaclab/controller/harness_core.py#L69 'entry = {"n": n, "status": "running", "code": code,')) | same as test 1 continuous ([`core.py`](../test2-freestanding-mujoco/controller/core.py#L162-L163 'last = state.get("last_tool_return", state["started"])')) |
| Execution time | sum of `exec_wall_s`: program run plus reading `/obs` and `/truth` ([`run_episode.py:215-231`](../test1-arms-isaaclab/controller/run_episode.py#L215-L231 "t0 = time.time()")) | same ([`harness_core.py:72-89`](../test1-arms-isaaclab/controller/harness_core.py#L72-L89 "t0 = time.time()")) | measured on the robot machine from program start to after the final truth read ([`exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L78-L92 "t0 = time.time()")); excludes SSH |
| Robot time | `sim_time`, advanced by one control period (1/400 s in the cube scene) per control step ([`server.py:498`](../test1-arms-isaaclab/sim/server.py#L498 "self.sim_time += CONTROL_DT"), [`server.py:558`](../test1-arms-isaaclab/sim/server.py#L558 "self.sim_time += CONTROL_DT")) | same | MuJoCo `time`; `referee.robot_time_s` is the total |

Things to know when reading them:

- Continuous "thinking time" is everything between two tool calls: generation, CLI and MCP overhead, and rate-limit
  waits. The first call also includes starting the agent session.
- In turn-based runs a retried model call keeps only the last attempt's metadata, so time spent on earlier failed
  attempts is in the wall time but not in `llm_wall_s`
  ([`run_episode.py:198-205`](../test1-arms-isaaclab/controller/run_episode.py#L198-L205 "for attempt in range(3): # a hung or failed CLI")).
- Test 1 `sim_time` is never set back to zero while a plant runs
  ([`server.py:501-519`](../test1-arms-isaaclab/sim/server.py#L501-L519 "def reset(self) -> dict:")). Robot time for a run is the
  last `sim_time_after` minus the first `sim_time_before`. For the fastest Opus run that is 23.2 s; the clock at the
  end read 28.68 s because it already read 5.5 s at the start (`runs/20261103-132659-opus-5.5-xhigh-h1/run.json`).
  README versions before 0.2.0 gave the 29 s.
- In three test 1 runs the SDK was changed mid-run and each watched move replayed its full duration per slice
  ([test 1 README caveat](../test1-arms-isaaclab/README.md#benchmark-caveat-03112026)). The logs show it: in
  `opus-5.5-xhigh-2` turn 8, six moves of 0.6 s advanced the clock by 18.0 s. Robot and execution times of
  `opus-5.5-xhigh-2` (from turn 8), `astra-xhigh-2` (from turn 13) and `gemini-4-argon-high-1v` (from turn 2) are
  inflated. The Gemini pass in the README (95 minutes) is one of these runs.
- Test 2 robot time includes time before resets. A reset keeps the clock
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L129 "d.time = t if count else 0.0")).
- Scripted runs also record `total_wall_s`, from before the plant start to the verdict
  ([`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L85 'data["total_wall_s"]')).
- The test 1 referee's 2-second hold happens after the last program and is not in any step's robot time.

[run-format.md](run-format.md#recomputing-the-readme-numbers) has a script that recomputes the README numbers from
the logs, and `tests/test_readme_claims.py` checks them on every change.

## What is hand-written and what is trained

| Setup | Hand-written | Trained or learned |
|---|---|---|
| Test 1 (all prompt versions) | Plant PD control, cosine joint interpolation ([`server.py:521-560`](../test1-arms-isaaclab/sim/server.py#L521-L560 "def act(self, payload: dict) -> dict:")); FK and position IK in numpy ([`kin.py`](../test1-arms-isaaclab/controller/kin.py)); hand geometry helpers ([`robot_sdk.py:273-304`](../test1-arms-isaaclab/controller/robot_sdk.py#L273-L304 "# Right hand geometry from the SHARPA Wave meshes")) | Jev, an external judgment model, watches every move by default and answers `jev.ask` ([`robot_sdk.py:195-267`](../test1-arms-isaaclab/controller/robot_sdk.py#L195-L267 "class Jev:")). The pelvis is fixed, so no balance controller is needed |
| Test 2 bare | Plant PD motors only ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L152-L161 "def tick(self):")). Everything else is written by the model during the run | None. The plant now refuses the trained walking policy in this setup; in the published runs `robot.locomotion()` could have reached it, and no program called it |
| Test 2 Harness 1 | Balance (centre of mass and capture point with ankle torques, [`harness/h2.py:319-378`](../test2-freestanding-mujoco/harness/h2.py#L319-L378 "def tick(self, n=1):")), slow stepping ([`harness/h2.py:472-552`](../test2-freestanding-mujoco/harness/h2.py#L472-L552 "def step(self, side, dx=0.0, dy=0.0")), MuJoCo-Jacobian IK, pinch grasp from a precomputed table, colour threshold cube finder ([`harness/h2.py:799-817`](../test2-freestanding-mujoco/harness/h2.py#L799-L817 "def find_cube(self, snap=None, size=0.05):")) | Jev, only when the program asks. The walking policy is refused, as in bare |
| Test 2 Harness 2 | Hand servo, grip reflex, `walk_to` steering on top of the policy, `pick`, `carry`, `place_in_box`, cube finder ([`harness2/h2.py:283-351`](../test2-freestanding-mujoco/harness2/h2.py#L283-L351 "def _servo(self, side, h):"), [`harness2/h2.py:471-579`](../test2-freestanding-mujoco/harness2/h2.py#L471-L579 "# ---------- walking: steering the built-in"), [`harness2/h2.py:811-964`](../test2-freestanding-mujoco/harness2/h2.py#L811-L964 "def pick(self, center, yaw=0.0, width=0.05")) | Leg policy `plant/walk/policy.onnx`, run by the plant every tick while locomotion is on ([`plant/walk/walker.py:155-168`](../test2-freestanding-mujoco/plant/walk/walker.py#L155-L168 "def step(self, cmd_vx: float, cmd_vy: float")); Jev watching every skill |

About the walking policy: the repo has the exported ONNX file and
[`policy_spec.json`](../test2-freestanding-mujoco/plant/walk/policy_spec.json), which describes observations, actions,
gains, training stages and randomisation. The checkpoint path names `rsl_rl` and the note says "interim: run ft1
iteration 2600" ([`policy_spec.json:3-4`](../test2-freestanding-mujoco/plant/walk/policy_spec.json#L3-L4 '"checkpoint": "/workspace/runs/logs/rsl_rl/')). The
training code is not in the repo, so the README's "PPO" cannot be checked here. The policy reads the true pelvis
orientation, angular velocity and joint states from the simulator with no noise
([`plant/walk/walker.py:135-153`](../test2-freestanding-mujoco/plant/walk/walker.py#L135-L153 "def observation(self, cmd: np.ndarray)")).

`harness/pinch_table.json` and `harness2/pinch_table.json` (finger shapes by opening width) are read by the
harnesses ([`harness/h2.py:627-633`](../test2-freestanding-mujoco/harness/h2.py#L627-L633 "def _pinch_table(self):")); the script that
made them is not in the repo.

## What the model is told beyond the task

Test 1:

- v1 gives the joint values of NVIDIA's scripted right-hand pinch
  ([`prompts/system.md`](../test1-arms-isaaclab/prompts/system.md "NVIDIA's own scripted demo with this hand used a two-finger thumb-index pinch"))
  and the table and pelvis coordinates ([`prompts/system.md`](../test1-arms-isaaclab/prompts/system.md "A table top lies at z = 1.035")).
- v2 adds the open version of that pinch, the cube's start position, the height an earlier run lifted it to, the
  hand's measured sag under load, and nine lessons from earlier attempts at the same task
  ([`prompts/system_v2.md`](../test1-arms-isaaclab/prompts/system_v2.md "In an earlier run the right hand grasped it there and lifted it to about z = 1.19."),
  [`prompts/system_v2.md`](../test1-arms-isaaclab/prompts/system_v2.md "## Guidance from earlier runs")). The repo does not
  say which runs the lessons came from.
- v3 (whole hand) gives a step-by-step whole-hand grasp recipe and the general lessons
  ([`prompts/system_v3_fullhand.md`](../test1-arms-isaaclab/prompts/system_v3_fullhand.md "## Use the whole hand")).
- v4 (duvet) gives facts measured in an earlier gripping test and reference images of people handling a duvet cover
  ([`prompts/system_v4_bed.md`](../test1-arms-isaaclab/prompts/system_v4_bed.md "## What we measured about gripping this cloth")).
  The images are not in the repo.
- Continuous runs can have extra notes appended to the first message
  ([`controller/run_harness.py:70-71`](../test1-arms-isaaclab/controller/run_harness.py#L70-L71 "if args.notes:")). No continuous test 1
  run folder has its transcript, so whether notes were used cannot be checked.

Test 2:

- All prompts give the table and bin geometry; the bare prompt says the cube lies on the table without coordinates
  ([`prompts/bare.md`](../test2-freestanding-mujoco/prompts/bare.md "An orange cube, 5 cm on each side and 80 g, lies on the table.")).
- The harness prompts say where to aim a grasp on a box (18 mm or 24 mm below the top face) and how to call each skill
  ([`prompts/harness.md`](../test2-freestanding-mujoco/prompts/harness.md "about 18 mm below its top face"),
  [`prompts/harness2.md`](../test2-freestanding-mujoco/prompts/harness2.md "about 24 mm below its top face")).
- The Astra runs got the Codex preamble "Use only the supplied robot interface. No other tools, delegation, model
  APIs, keys or paid usage." in front of the prompt file, inside the first message (see above). The Claude runs got
  the prompt file as a system prompt and no preamble.
- The harnesses were developed against the same scenes. The developer scripts in
  [`tests/`](../test2-freestanding-mujoco/tests/) (pick, walk, carry and others) run harness code against the
  benchmark scenarios. `place_in_box` defaults (`half=0.13`, `top_z=0.90`) match this bin
  ([`harness2/h2.py:935`](../test2-freestanding-mujoco/harness2/h2.py#L935 "def place_in_box(self, center_xy, half=0.13, top_z=0.90")).

## Where the README or a prompt disagrees with the code

Still open:

1. **Touch sensing in test 1.** The test 1 README says fingertip touch is not exposed
   ([`test1-arms-isaaclab/README.md`](../test1-arms-isaaclab/README.md "Fingertip touch sensing is not exposed yet.")). Every
   observation includes `right_hand_touch_N` ([`sim/server.py:355`](../test1-arms-isaaclab/sim/server.py#L355 '"right_hand_touch_N": self._touch(),')),
   and the v3 prompt documents it.
2. **Vision noise in test 1.** The v2 and v3 prompts say the vision system averages several frames and is noisy by
   about 2 mm ([`prompts/system_v2.md`](../test1-arms-isaaclab/prompts/system_v2.md "The vision system averages several frames, so each reading is noisy by about 2 mm."),
   [`prompts/system_v3_fullhand.md`](../test1-arms-isaaclab/prompts/system_v3_fullhand.md "The vision system averages frames, so each reading is noisy by about 2 mm.")).
   The code does not average; the noise is a launch flag with a 5 mm default
   ([`sim/server.py:32`](../test1-arms-isaaclab/sim/server.py#L32 'parser.add_argument("--vision_noise_m",'),
   [`sim/server.py:382`](../test1-arms-isaaclab/sim/server.py#L382 "seen = cube + self.rng.normal(0.0, args_cli.vision_noise_m, 3)")).
   Comparing `cube_after` with `truth_after.cube_true` in the logs gives a standard deviation per axis of 4.1 to 5.3 mm
   for the v1 runs and 2.1 to 2.5 mm for the v2 and v3 runs, so the plant was restarted with a different flag between
   them. The flag is not recorded in `run.json`. The test 1 README says about 5 mm.
3. **"The model gets one tool."** (README) The v1 test 1 runs had no tools; the model answered with a code block that
   the controller ran.
4. **Pick aim point in Harness 1.** The prompt says about 18 mm below the box's top face
   ([`prompts/harness.md`](../test2-freestanding-mujoco/prompts/harness.md "about 18 mm below its top face")); the code's docstring
   says about 15 mm ([`harness/h2.py:704`](../test2-freestanding-mujoco/harness/h2.py#L704 "about 15 mm below the top face")).
5. **Furniture contact in Harness 2.** The Harness 2 prompt says "The hand must never touch the furniture; the referee
   measures it" ([`prompts/harness2.md`](../test2-freestanding-mujoco/prompts/harness2.md "The hand must never touch the furniture; the referee measures it.")).
   The original verdict records it and ignores it
   ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L46 'ok = truth["cube_in_bin"] and upright')).
   The strict verdict fails a Harness 2 run with any contact
   ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L175 'if cond == "harness2" or (cond is None and hf == 0):')),
   so the prompt now holds for the strict verdict only. The Fable carry pass had 11.1 s of hand contact.

Fixed, in the code or in the README (the published runs are as they were):

6. **Bare robot-time budget.** The bare prompt says 180 s of robot time per program
   ([`prompts/bare.md`](../test2-freestanding-mujoco/prompts/bare.md "One program may use at most 180 seconds of robot time")).
   The published runs had 300 s in every setup. Since #20 the code gives bare 180 s, as the prompt always said.
7. **"Nothing trained" in bare.** The bare prompt says there is no walking controller
   ([`prompts/bare.md`](../test2-freestanding-mujoco/prompts/bare.md "There is no balance controller, no walking controller")), but in the
   published runs `robot.locomotion()` would have switched on the trained policy. Since #20 the plant refuses it outside
   Harness 2. No published bare program called it, so their results stand.
8. **"It cannot touch the simulator."** (README) In test 1 the program can reach every plant endpoint, including ground
   truth and reset; only the prompt forbids it. In test 2 the operator socket is root-only on a pod and that holds.
   Since 0.2.0 the README says this next to the sentence. In local mode none of this holds (see [Local mode](#local-mode)).
9. **README numbers corrected in 0.2.0**: "29 seconds of robot motion" (23.2 s), "the cover still covered 97%" (the
   lowest value; it was back at 100% at the end), "jev.ask() is optional" (test 1 calls Jev on every move of 0.3 s or
   longer by default, [`controller/robot_sdk.py:112-136`](../test1-arms-isaaclab/controller/robot_sdk.py#L112-L136 "if not watch or duration < 0.3:")),
   and the list of files in a run folder. [CHANGELOG.md](../CHANGELOG.md) lists them.
10. **`run.py` docstring.** At 0.1.0 it listed only `bare` and `harness` and said nothing in either is trained
    ([0.1.0: `controller/run.py:3-7`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/controller/run.py#L3-L7 "python3 controller/run.py --pod POD --cond bare|harness")),
    while the script also ran `harness2`. It now lists all three.
11. **Rebuilding the MuJoCo scene.** At 0.1.0 `plant/export_model.py` read the vendor files from a folder outside the
    repository ([0.1.0: `plant/export_model.py:24`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/plant/export_model.py#L24 'hb.V = Path.home() / "projects/fable-robot/vendor"')).
    It now builds from `vendor/` in the repo, and CI checks that the build reproduces the committed `kinematics.json`
    and `standing_qpos.npy`.

## Threats to validity

Where a threat is closed for new runs, it still applies to the published ones.

**One run per cell.** Every cell in the README tables is one run, except Harness 2 pick with two, and each Astra
effort level is one run. Every published test 2 run used noise seed 0, and test 1 seeds its noise with 0
([test 1 `sim/server.py:308`](../test1-arms-isaaclab/sim/server.py#L308 "self.rng = np.random.default_rng(0)")), but the
noise a run sees depends on how many observations were taken before, and the model's own sampling is not seeded. A
single pass or fail says little about the pass rate. New test 2 runs can take another seed (`--seed`), which makes
repeat runs possible; none have been made.

**Model comparisons are confounded.** In test 1 the three models ran through different wrappers (Claude Code, Codex,
`agy` and later a plain Vertex call) and, between v1 and v2, both the prompt and the harness style changed. In test 2
Opus and Fable never ran in the same setup, Opus ran at effort `xhigh` and Fable at `high`, and the Astra runs got the
prompt inside the first message through Codex instead of as a system prompt (`model` in each `run.json`). The test 1
cube runs with Opus are two v1 turn-based runs, one v2 continuous run and one whole-hand run, and all four passed. The
README's "3 of 3" leaves out the whole-hand run and mixes two prompt versions and two harness styles.

**The bare carry pass is a throw.** The original verdict only checks that the cube ends in the bin and the robot is
upright. The bare carry run threw the cube from where the robot started (see [Referee](#referee-1)). The strict verdict
fails it; the original pass stands in the README table.

**The code changed under runs.**

- Test 1: the SDK on the controller changed while three v1 runs were in progress, which inflated their timing
  ([test 1 README](../test1-arms-isaaclab/README.md#benchmark-caveat-03112026)). The repo's SDK is the later
  version. The v1 runs before the change had no watchdog at all, and the watchdog text in `opus-5.5-xhigh-2` turn 8
  says "noisy by about 5 mm, so changes under about 12 mm can be noise", while the published SDK says 2 mm and 6 mm
  ([`controller/robot_sdk.py:191`](../test1-arms-isaaclab/controller/robot_sdk.py#L191 '"vision_noise_note": "cube positions from vision are')).
  Running v1 with the published code is not the same experiment.
- Test 2, November: `runs/20261115-211818-h2-carry-fable-1/run.json` has the note "stopped at call 25 to restart on
  the fixed harness (reach path, open hand)". The pick and walk runs started in the same minute used the earlier
  Harness 2: in `h2-pick-fable-1` the cube finder's output has no `surface_z` key, which the published
  [`harness2/h2.py:1062`](../test2-freestanding-mujoco/harness2/h2.py#L1062 'return {"center": ctr, "top_z": top_z, "surface_z"') returns. The
  furniture-contact fields appear only in the last two November runs' referee blocks, so the plant and `run.py` also
  changed during the session.
- Test 2, December: the code that made the Astra runs is not in the history in the form that ran (see
  [Which code made which runs](#which-code-made-which-runs)).
- No published run records its commit, the SDK version or the plant's launch flags. Test 2 runs made since #23 record
  all of that in `provenance`, and `tools/verify_run.py` compares a run with a checkout. Test 1 records none of it.

**Results differ in the last digits between machines.** The same scripted test 2 episode gives the same verdict on a
Mac and on Linux CI, but not the same trajectory: MuJoCo and NumPy give different last bits on different CPUs, and in
a grasp the differences grow to a few hundredths of a radian in a finger joint
([quickstart-local.md](quickstart-local.md#same-verdicts-different-last-digits)). On one machine a run repeats exactly.
`provenance` records the Python and package versions on the plant side, but not the CPU, the operating system or the
packages in the programs' own Python.

**Prompts were tuned on earlier runs.** The v2 lessons come from earlier attempts at the same task. The bed prompt's
gripping facts come from a test in the same scene. Test 2 was run only with Claude and GPT models through their vendor
CLIs, and the harness skills were developed against the same three scenarios. How the prompts and harnesses would do
with other models is untested.

**The referees are simple on purpose.** Test 1 checks one number twice. The test 2 original verdict checks end states,
plus the hold time for pick; the strict verdict closes three of its holes for new runs. See the lists above.

**Another model is in the loop.** Jev watches moves by default in test 1 and every skill in Harness 2, and can stop
them. In test 1 its answers are in each step's `events`. In test 2 the Jev proxy writes its log on the controller
machine ([`controller/jev_proxy.py`](../test2-freestanding-mujoco/controller/jev_proxy.py#L20 'LOG = Path(__file__).resolve().parent.parent / "runs" / "jev_log.jsonl"'),
[`controller/jev_proxy.py`](../test2-freestanding-mujoco/controller/jev_proxy.py#L62-L63 'with LOG.open("a") as f:')), and that log is
not in the repo. Jev's model version is not recorded anywhere. Results with Jev are not results of the planning model
alone.

**Operator decisions.** Some `run.json` files were annotated by hand after the run: statuses starting with `aborted:`
in four test 1 runs (`gemini-4-argon-high-1`, `-1r`, `cover-off-1`, `cover-off-2`), `stopped_by_operator` plus a
`note` field in `h2-carry-fable-1`, and `cancelled` on the run and its last step in the two interrupted Astra runs,
which have a `NOTE.md`. No code writes these values. The README summary leaves out the aborted and stopped runs and
the test 1 whole-hand run (a pass).

**Shared machines.** All November test 2 runs list the same `pod`, and so do all December ones; several started within
seconds of each other. Parallel runs compete for CPU, which affects execution wall time but not robot time. The
sandbox does not stop one run's program from reaching another run's robot (see [SECURITY.md](../SECURITY.md)); the
published programs show no sign of it. In test 1, `cover-off-4` started on the simulator `cover-off-3` was still
using (both list `api` `http://127.0.0.1:18769`): its start reset the bed between turns 30 and 31 of `cover-off-3`, and
for 8 minutes both sessions sent programs to one robot. `tests/test_run_structure.py` records this.

**Simulation to reality.**

- Joint angles, velocities, torques, the IMU and touch are exact in both tests
  ([test 1 `sim/server.py:341-361`](../test1-arms-isaaclab/sim/server.py#L341-L361 "def obs(self) -> dict:"),
  [test 2 `plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L330-L345 "nz = self.rng.normal(0, 1, 3)")).
- Test 1 "vision" is the true position plus noise, not a camera. Test 2 renders a clean synthetic image with exact
  depth.
- Physics waits while the model thinks. A real robot keeps moving, a held object keeps slipping, and a falling robot
  keeps falling.
- In test 1 the pelvis is fixed, and in the duvet scene `walk_to` moves the base along a smooth path with no legs
  involved ([`sim/server.py:457-499`](../test1-arms-isaaclab/sim/server.py#L457-L499 "def walk(self, payload: dict) -> dict:")).
- The walking policy reads exact simulator state ([`plant/walk/walker.py:135-153`](../test2-freestanding-mujoco/plant/walk/walker.py#L135-L153 "def observation(self, cmd: np.ndarray)")).
- Motors are ideal PD loops with a torque clip; a joint without a force range in the model gets 5 Nm
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L80-L81 "fr = m.actuator_forcerange[:, 1].copy()")). There is no
  motor latency, backlash or heating.
- The cube is a rigid box, and contact is MuJoCo's soft contact with extra no-slip iterations.

**Thinking time is not model compute.** It was measured through subscription CLIs over the network and includes
rate-limit waits (the Claude Code transcripts contain `rate_limit_event` lines). The test 1 README's "36x faster
within a year" is a projection, not a measurement.

## Reproducibility gaps

- The `.mjb` scenes are not in the repo; `plant/export_model.py` builds them from `vendor/`
  ([quickstart-local.md](quickstart-local.md#2-build-the-robot-model)).
- The walking policy's training code and the files `policy_spec.json` mentions (`verify.py`, `h2plus_train.xml`) are
  not in the repo.
- The generator for `pinch_table.json` is not in the repo.
- Test 1 loads the robot USD from a pinned Unitree commit
  ([`sim/server.py:57-60`](../test1-arms-isaaclab/sim/server.py#L57-L60 "H2_PLUS_USD = (")) and Isaac Lab from a pinned commit
  ([`pod/setup.sh:4`](../test1-arms-isaaclab/pod/setup.sh#L4 'ISAACLAB_REF="${ISAACLAB_REF:-542e0077614fe1e5cdbe45eece3fe036cf42da16}"')).
  On a test 2 pod, `pod/setup.sh` pins MuJoCo and numpy but not SciPy, Pillow, OpenCV or onnxruntime
  ([`pod/setup.sh:10-14`](../test2-freestanding-mujoco/pod/setup.sh#L10-L14 "uv pip install -q --python /srv/plantenv/bin/python")).
  `pyproject.toml`, which the local quickstart installs from, pins MuJoCo exactly and gives ranges for the rest.
- Test 1 stores none of its launch flags (`--vision_noise_m`, `--hand_start`) or controller flags (`--notes`,
  `--images`) with the runs. Test 2 runs made since #23 store the seed, the limits and the hashes of what they ran.
