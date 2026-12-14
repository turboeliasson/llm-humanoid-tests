# Open questions and future work

Gaps found while documenting the method, each written so it can be filed as an issue as it stands. They come from
the code and the published logs; [methodology.md](methodology.md) has the background. Sections 1 to 12 are filed as
issues #7 to #18 in the same order. Each says where it stands: done (with the pull request that did it), partly done
(with what is left), or open. Sections 13 to 17 were found while bringing the docs in line with the code after #20 to
#24, and are not filed yet.

Work that is done changes what new runs measure. It never changes a published run, so a gap that is closed for new runs
still applies to the published ones.

| # | Section | State |
|---|---|---|
| 1 | [Repeat every cell and record the seeds](#1-repeat-every-cell-and-record-the-seeds) | partly done (#23) |
| 2 | [Run every model in every setup at matched settings](#2-run-every-model-in-every-setup-at-matched-settings) | partly done (#23) |
| 3 | [Carry referee: require a carried cube and count furniture contact](#3-carry-referee-require-a-carried-cube-and-count-furniture-contact) | done (#24) |
| 4 | [Pick referees: check that the hand holds the cube](#4-pick-referees-check-that-the-hand-holds-the-cube) | partly done (#24, test 2 only) |
| 5 | [Walk referee: check the three seconds of standing still](#5-walk-referee-check-the-three-seconds-of-standing-still) | done (#24) |
| 6 | [Add a cold-start prompt](#6-add-a-cold-start-prompt) | open |
| 7 | [Freeze and record the code and settings of every run](#7-freeze-and-record-the-code-and-settings-of-every-run) | done for test 2 (#23) |
| 8 | [One definition for each timing number](#8-one-definition-for-each-timing-number) | open |
| 9 | [Publish the missing run files](#9-publish-the-missing-run-files) | open, new runs write more |
| 10 | [Make the bare setup match its prompt](#10-make-the-bare-setup-match-its-prompt) | done (#20) |
| 11 | [Run test 1 programs in a sandbox](#11-run-test-1-programs-in-a-sandbox) | open |
| 12 | [Close the test 2 sandbox gaps](#12-close-the-test-2-sandbox-gaps) | open |
| 13 | [Record the machine, and say how far results may differ between machines](#13-record-the-machine-and-say-how-far-results-may-differ-between-machines) | open |
| 14 | [Give each local plant its own name](#14-give-each-local-plant-its-own-name) | open |
| 15 | [Test 1 pick referee: check what holds the cube](#15-test-1-pick-referee-check-what-holds-the-cube) | open |
| 16 | [Stand referee: check the hand above the head](#16-stand-referee-check-the-hand-above-the-head) | open |
| 17 | [Keep local model runs out of `runs/`](#17-keep-local-model-runs-out-of-runs) | open |

---

## 1. Repeat every cell and record the seeds

**State: partly done.** Since #23 test 2 takes `--seed`, passes it to the plant, and records it in `run.json`
(`provenance.seed`, and the seed the plant reports, `seed_plant_reported`). Still to do: test 1 has no seed option, no
cell has repeat runs, and the README tables show single results.

**Why it matters.** Every cell in the README tables is one run, except Harness 2 pick with two, and the Astra sweep has
one run per effort level. One pass or one fail says little about how often a model succeeds. The noise a run sees
also depends on how many observations came before, so the same seed does not mean the same noise for two different
models.

**Where.** [test 1 `sim/server.py:308`](../test1-arms-isaaclab/sim/server.py#L308 "self.rng = np.random.default_rng(0)"),
[test 2 `plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L98 "self.rng = np.random.default_rng(seed)"),
[test 2 `controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L41 'ap.add_argument("--seed"').

**Done when.**

- ~~Both plants take a `--seed` option and every `run.json` records it.~~ Done for test 2 (#23); test 1 still seeds
  with 0 and records nothing.
- Each published cell has at least five runs with different seeds.
- The README tables show passes out of runs (for example "3 of 5") and say how many runs each cell has.

## 2. Run every model in every setup at matched settings

**State: partly done.** `run.json` records the agent CLI's version since #23 (`provenance.agent_cli_version`). No new
comparison runs.

**Why it matters.** The README says the test 2 table is not a model comparison, and it is not: Opus ran only in bare
and Harness 1 at effort `xhigh`, Fable only in Harness 2 at `high`, and GPT-6.3 Astra only in Harness 2 carry, through
Codex, with the prompt inside its first message (`model` in each `run.json`). In test 1 the three models ran through
different wrappers (Claude Code, Codex, `agy`, a plain Vertex call), and the prompt version changed between rounds.

**Where.** [test 2 `controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L36 'ap.add_argument("--model", default="opus"'),
[test 2 `controller/adapters/codex.py`](../test2-freestanding-mujoco/controller/adapters/codex.py#L49 "def build_prompt(system_prompt: str"),
[test 1 `controller/bench.py:21-26`](../test1-arms-isaaclab/controller/bench.py#L21-L26 "LANES = ["),
[test 1 `controller/run_episode.py:91-151`](../test1-arms-isaaclab/controller/run_episode.py#L91-L151 "def ask_llm(system: str, prompt: str, llm: str)").

**Done when.**

- Every model in a comparison has runs in every setup and task of that comparison, with the same prompt version.
- Effort or thinking settings are matched, or each model's highest setting is used and the table says so.
- ~~`run.json` records the CLI or API version next to the model id.~~ Done (#23) for the two CLIs; the
  OpenAI-compatible adapter has no CLI and records its server settings instead.

## 3. Carry referee: require a carried cube and count furniture contact

**State: done in #24** (issue #9 closed), as a second verdict, `referee.strict`, next to the original one. Three
differences from the plan below: the plant records whether the cube touches any part of a hand, not only a pad; the
drop height is measured but not limited, because the task text gives no height and a release over the footprint
already rules out a throw from a distance; and furniture contact fails the strict verdict in Harness 2 only, because
only that prompt asks for it. The README does not show `hand_on_furniture_s`;
[astra-6.3-effort-sweep.md](astra-6.3-effort-sweep.md) and the log browser do. The published runs keep their original
verdicts: the bare carry throw still passes the original verdict and fails the strict one
([strict-referee.md](strict-referee.md#the-published-runs-re-scored)).

**Why it matters.** The carry referee passes if the cube ends in the bin and the robot is upright. The bare carry pass
threw the cube from where the robot started: `max_cube_lift_m` is 0.7542 and the pelvis ended at (-0.0068, -0.001),
1.3 m from the bin (`runs/20261115-201514-bare-carry-opus-1/run.json`). The Harness 2 prompt says the referee measures
hand contact with furniture, and the Harness 2 carry pass had a hand on the furniture for 11.1 s, but contact does
not affect the original verdict.

**Where.** [`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L46 'ok = truth["cube_in_bin"] and upright'),
[`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L161-L173 'elif scenario == "carry":'),
[`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L223 "def strict_tick(self, ok):"),
[`prompts/harness2.md`](../test2-freestanding-mujoco/prompts/harness2.md "The hand must never touch the furniture; the referee measures it.").

**Done when.**

- ~~The plant records, per tick, whether the cube touches a hand pad, and where the cube was when the last hand
  contact ended.~~
- ~~A new strict verdict for carry also requires that the last hand contact ended with the cube centre inside the
  bin's 0.40 m footprint~~ and no more than 0.25 m above the bin floor (measured only, see above).
- ~~`hand_on_furniture_s` either counts against a pass or the Harness 2 prompt stops saying the referee measures it.~~
- ~~The old `success` stays, so old and new runs remain comparable.~~

## 4. Pick referees: check that the hand holds the cube

**State: partly done.** The test 2 half is done in #24: the strict pick rule `held_in_right_hand` needs at least 2 s
of the lift hold on which the cube touches the right hand and nothing else and no robot part leans on anything. A
thumb-and-finger pinch is measured (`max_pinch_hold_s`), not required, because the task text says "with the right
hand" and not how. The test 1 half is not done; it is now [section 15](#15-test-1-pick-referee-check-what-holds-the-cube).
The published test 2 picks cannot be re-scored from what they recorded
([strict-referee.md](strict-referee.md#the-published-runs-re-scored)).

**Why it matters.** Test 1 passes if the cube's bottom is 10 cm above the table now and after 2 more seconds. Test 2's
original verdict counts any 2 s with the cube 10 cm up and the pelvis upright. Neither checks what holds the cube, so
a cube resting on a forearm or wedged against the body would pass. Test 2's original verdict checks leaning only at
the end, not during the hold.

**Where.** [test 2 `controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L139-L149 'if scenario == "pick":'),
[test 2 `plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L249-L251 "held = ok and right and not other and not self.leaning()"),
and for test 1 see section 15.

**Done when.**

- ~~Test 2's hold counter also requires the cube to touch the right hand, to touch nothing else, and the robot to have
  no leaning contact, on every tick of the hold.~~ Done (#24), with any part of the right hand instead of the thumb pad
  and a finger pad.
- Test 1: see section 15.
- ~~Both are new fields next to the old verdict, and the docs give the thresholds.~~ Done for test 2
  ([strict-referee.md](strict-referee.md)).

## 5. Walk referee: check the three seconds of standing still

**State: done in #24** (issue #11 closed). The strict walk rules need at least 3 s at the end on which the pelvis
moves slower than 0.05 m/s horizontally, each sole carries at least 73 N and nothing but soles and hands touches
anything, and the pelvis inside the target area on every tick of those 3 s. The two published walk passes cannot be
re-checked, because the plant did not record speed per tick; [strict-referee.md](strict-referee.md#the-published-runs-re-scored)
says so and gives what their logs show.

**Why it matters.** The walk task says "then stand still on its own feet for at least 3 seconds". The original verdict
only checks the final pelvis position, uprightness and leaning. A robot that is still drifting at the end can pass.

**Where.** [`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L28 '"walk": "The robot stands about 1.3 m'),
[`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L150-L160 'elif scenario == "walk":'),
[`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L255-L261 "# walk: standing still = slow pelvis").

**Done when.**

- ~~The plant tracks how long the pelvis has moved slower than 0.05 m/s horizontally with both soles loaded.~~
- ~~The walk referee also requires at least 3 s of that at the end, inside the target area.~~
- ~~The old verdict is kept, and the three published walk runs are re-checked if their logs allow it, or the docs say
  they cannot be.~~

## 6. Add a cold-start prompt

**State: open.**

**Why it matters.** Every test 1 prompt gives the joint values of NVIDIA's scripted pinch, and v2 adds results and
lessons from earlier runs of the same task. The test 2 harness skills were developed against the same scenes they are
tested on. No run shows what a model does with only the robot's description and the task.

**Where.** [`prompts/system.md`](../test1-arms-isaaclab/prompts/system.md "NVIDIA's own scripted demo with this hand used a two-finger thumb-index pinch"),
[`prompts/system_v2.md`](../test1-arms-isaaclab/prompts/system_v2.md "## Guidance from earlier runs"),
[`prompts/system_v3_fullhand.md`](../test1-arms-isaaclab/prompts/system_v3_fullhand.md "## Use the whole hand"),
[test 2 `tests/`](../test2-freestanding-mujoco/tests/),
[test 2 `harness2/h2.py:935`](../test2-freestanding-mujoco/harness2/h2.py#L935 "def place_in_box(self, center_xy, half=0.13, top_z=0.90").

**Done when.**

- A new test 1 prompt file with the same SDK description but no demo joint values, earlier results or lessons, and
  runs with it for each model.
- For test 2, a scene variant with the cube and bin moved, so harness defaults tuned to the published scene do not
  apply, and runs in it.
- The README says which prompt and scene every result used.

## 7. Freeze and record the code and settings of every run

**State: done for test 2 in #23** (issue #13 closed). Every test 2 run made since then has a `provenance` block in
`run.json`: the commit and whether the tree had uncommitted changes, the SHA-256 of the prompt, controller, referee,
plant, SDK, harness and model files it used, the versions on the plant side, the setup's limits and the seed. The run
folder keeps `system.md` and `prompt.txt`, and `tools/verify_run.py` compares a run with a checkout
([run-format.md](run-format.md#runjson-provenance)). Two differences from the plan: the run records hashes of the SDK
and harness instead of copies of them, and the plant reports the seed it started with rather than all its arguments
(the seed is its only setting besides the name and scenario). Not done: test 1, whose controllers record none of this;
that matters only if test 1 is run again. The published runs of both tests have no provenance.

**Why it matters.** The code changed under runs. In test 1 the SDK changed during three v1 runs and inflated their
timing. In test 2 Harness 2 was fixed between the first and second Fable runs (the note in
`runs/20261115-211818-h2-carry-fable-1/run.json`; `h2-pick-fable-1`'s cube finder output lacks the `surface_z` key the
published harness returns), and the referee gained fields. The test 1 vision noise was about 5 mm in v1 runs and about
2 mm in v2 runs, set by a launch flag that no log records.

**Where.** [test 1 `controller/run_harness.py:52-65`](../test1-arms-isaaclab/controller/run_harness.py#L52-L65 'run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{args.label}"'),
[test 1 `controller/run_episode.py:176-184`](../test1-arms-isaaclab/controller/run_episode.py#L176-L184 'run_id = time.strftime("%Y%m%d-%H%M%S") + (f"-{args.label}"'),
[test 1 `sim/server.py:29-39`](../test1-arms-isaaclab/sim/server.py#L29-L39 'parser = argparse.ArgumentParser(description="Lockstep H2 Plus'),
[test 2 `controller/provenance.py`](../test2-freestanding-mujoco/controller/provenance.py "def collect(entry: str, cond: str").

**Done when.**

- ~~Every `run.json` records the git commit, whether the tree had uncommitted changes, and a SHA-256 of each prompt,
  SDK, harness and plant file the run used.~~ Test 2 only.
- ~~The plants report their launch arguments and the controller stores them~~ (test 2: the seed). Test 1's
  `--vision_noise_m`, `--hand_start`, `--notes` and `--images` are still not recorded.
- The controllers copy the system prompt, SDK and harness into the run folder at the start. Test 2 copies the prompt
  and hashes the rest.

## 8. One definition for each timing number

**State: open.** Since 0.2.0 `tests/test_readme_claims.py` recomputes the README's timing numbers from the logs on
every change, and the README's "29 seconds" became 23. The definitions themselves have not changed.

**Why it matters.** "Wall time" is `finished - started` for turn-based test 1 runs and `last_tool_return - started`
elsewhere. "Thinking time" in continuous runs includes CLI, MCP and rate-limit overhead, and in turn-based runs it
leaves out retried calls. The test 1 robot clock is never reset, so a run's robot time has to be computed as a
difference. Three test 1 runs have inflated robot and execution times, and one of them is the Gemini pass in the
README.

**Where.** [test 1 `controller/run_episode.py:198-205`](../test1-arms-isaaclab/controller/run_episode.py#L198-L205 "for attempt in range(3): # a hung or failed CLI"),
[test 1 `controller/harness_core.py:64-70`](../test1-arms-isaaclab/controller/harness_core.py#L64-L70 'last = state.get("last_tool_return", state["started"])'),
[test 2 `controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L162-L163 'last = state.get("last_tool_return", state["started"])'),
[test 1 `sim/server.py:501-519`](../test1-arms-isaaclab/sim/server.py#L501-L519 "def reset(self) -> dict:").

**Done when.**

- Every run records the same end mark and robot time measured from its own start.
- Thinking time is split into the model's own time (from transcript or API timings) and harness overhead.
- ~~The README numbers are regenerated from the logs~~ (0.2.0), and the three inflated runs are marked wherever their
  times appear.

## 9. Publish the missing run files

**State: open.** New test 2 runs write more into their folders: `system.md` and `prompt.txt` with every adapter, and
`traj.npz` for local runs. None of that reaches the published runs, and on a pod the trajectory still stays on the pod.
The Astra runs were published with the same file selection as the earlier ones, so they lack `system.md`,
`prompt.txt` and their trajectories too ([astra-6.3-effort-sweep.md](astra-6.3-effort-sweep.md#run-folders)).

**Why it matters.** The code writes files that are not in the repo: `system.md` in every run folder, the agent
transcript and `events.jsonl` of every continuous test 1 run, and the test 2 trajectory dumps. Without the
transcripts, nobody can check what the continuous test 1 models were told in their first message; without the
trajectories, the cube's path cannot be re-scored by a stricter referee, which is part of why six published test 2
passes have no strict verdict. None of the four duvet runs has a referee block.

**Where.** [test 1 `controller/run_episode.py:180`](../test1-arms-isaaclab/controller/run_episode.py#L180 '(run / "system.md").write_text(system)'),
[test 1 `controller/run_harness.py:72`](../test1-arms-isaaclab/controller/run_harness.py#L72 'transcript = run / "agent_transcript.jsonl"'),
[test 2 `controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L50 '(run / "system.md").write_text(system)'),
[test 2 `controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L120-L125 "def traj_path(pod_id: str").

**Done when.**

- Files that still exist are added to their run folders unedited.
- Each run folder with lost files has a `NOTE.md` that lists them (the two interrupted Astra runs have one, about their
  missing verdict).
- A check lists the files each run type must have, and new runs that miss one are not merged.
  `tests/test_run_structure.py` checks what is there against `run.json`, not what is missing.
- Test 2 runs on a pod copy at least the cube and pelvis tracks into the run folder.

## 10. Make the bare setup match its prompt

**State: done in #20** (issue #16 closed). [`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py#L16-L18 "ROBOT_TIME_S = {")
holds the rules: bare programs get 180 s of robot time, as the bare prompt always said, and only Harness 2 may switch
on the walking policy. `exec_code.py` sends them to the plant before every program, the plant refuses a `step` that
would switch the policy on in bare or Harness 1, and `tests/test_setups.py` fails if a prompt and the code disagree.
No prompt changed; the code changed to match the prompt instead. The published runs had 300 s in every setup and a
plant that would have run the policy for anyone; no published bare or Harness 1 program used either.

**Why it matters.** The bare prompt says there is no walking controller and that a program gets 180 s of robot time.
The bare SDK has `robot.locomotion()`, which turns on the trained walking policy, and the 0.1.0 plant accepted it from
any setup and gave every setup 300 s. Nothing stopped a run from using it and being reported as "nothing trained".

**Where.** [`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L137-L147 "def locomotion(self, vx: float = 0.0"),
[`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L423-L424 "if refused := step_refusal(r, self.walking_policy):"),
[`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L59 'op(name, {"op": "budget", "seconds": rule["robot_time_s"]'),
[`prompts/bare.md`](../test2-freestanding-mujoco/prompts/bare.md "One program may use at most 180 seconds of robot time").

**Done when.**

- ~~The plant refuses `loco` in bare runs.~~ Also in Harness 1.
- ~~The bare budget in the code and in the prompt agree.~~ The code was changed, not the prompt.

## 11. Run test 1 programs in a sandbox

**State: open.**

**Why it matters.** In test 1 the model's programs run on the controller machine as the operator's own user, with the
operator's environment variables, file system and network. The SDK reads the TypeSafe key in the same process, and the
plant's HTTP API, which has no authentication, includes ground truth and reset. Only the prompt keeps a program away
from them.

**Where.** [`controller/run_episode.py:215-220`](../test1-arms-isaaclab/controller/run_episode.py#L215-L220 "t0 = time.time()"),
[`controller/harness_core.py:73-76`](../test1-arms-isaaclab/controller/harness_core.py#L73-L76 "env = dict(os.environ, PYTHONPATH=str(ROOT /"),
[`controller/robot_sdk.py:201-209`](../test1-arms-isaaclab/controller/robot_sdk.py#L201-L209 "def _c(self):"),
[`sim/server.py:681`](../test1-arms-isaaclab/sim/server.py#L681 'server = ThreadingHTTPServer(("0.0.0.0",').

**Done when.**

- Programs run as a separate user or in a container, with an environment that holds only the robot address.
- Jev is reached through a proxy, as in test 2, so no key is visible to the program.
- `/truth`, `/reset` and `/record` are only on an interface the program cannot reach.
- A smoke test, like test 2's [`pod/smoke.sh`](../test2-freestanding-mujoco/pod/smoke.sh), shows that a program can do
  none of these.

## 12. Close the test 2 sandbox gaps

**State: open.** Nothing below has changed. The per-setup rules that #20 added travel over the operator socket, which
the program cannot reach on a pod, so they hold there. Local mode (`--pod local`, added in 0.2.0) has no sandbox at all
and says so ([SECURITY.md](../SECURITY.md#local-mode-is-not-a-sandbox)).

**Why it matters.** All runs on a machine share the `ai` user, every robot socket is world-writable, and step results
with ground truth are written without restrictive permissions. A program could read another run's files, command
another run's robot, or leave a background process that steps the robot while the model thinks. There is no network
isolation. In the harness setups MuJoCo is installed and `robot_only.mjb` is readable, so a program could simulate
the robot itself. The published programs show none of this, but the setup allows it. Details are in
[SECURITY.md](../SECURITY.md).

**Where.** [`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L35-L37 'res_dir = (Path(LOCAL) / "results" if LOCAL'),
[`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L57 'subprocess.run(["chown", "-R", "ai:ai", str(work)], check=False)'),
[`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L527 'serve(p, str(RUN / f"{a.name}.sock"), False, 0o666)'),
[`pod/install.sh`](../test2-freestanding-mujoco/pod/install.sh#L12 "[ -f model/robot_only.mjb ] && cp model/robot_only.mjb"),
[`pod/setup.sh`](../test2-freestanding-mujoco/pod/setup.sh#L13-L15 "[ -d /srv/aienv_h ] || uv venv").

**Done when.**

- Each run has its own user or container, and its robot socket is mode 0600 for that user.
- The results folder is closed to the program's user.
- Each program runs in its own process group, and the whole group is killed when it ends.
- Outbound network is blocked except for the Jev proxy.
- Harness programs get kinematics without a dynamic robot model they can step, or the docs state plainly that they
  can.
- [`pod/smoke.sh`](../test2-freestanding-mujoco/pod/smoke.sh) checks each of these.

## 13. Record the machine, and say how far results may differ between machines

**State: open.**

**Why it matters.** The same scripted test 2 episode gives the same verdict on a Mac and on Linux CI, but not the same
trajectory. MuJoCo gives different last bits on the two systems, and NumPy's `linalg.solve` and matrix products, which
the harnesses use for their kinematics, give different last bits on CPUs with and without AVX-512. In a grasp the
difference grows to 0.03 rad in a finger joint and changes the fourth decimal of the end position
([quickstart-local.md](quickstart-local.md#same-verdicts-different-last-digits)). A model run is longer and branches on
what its programs read, so two machines may end in different places. `provenance` records the Python, MuJoCo, NumPy
and onnxruntime versions on the plant side, but not the operating system, the CPU model or its features, NumPy's
linear algebra library, or anything about the Python the programs run in, whose NumPy the harnesses use
([run-format.md](run-format.md#runjson-provenance) lists what it leaves out). CI checks that three stand runs repeat
exactly; nothing checks a tolerance across machines.

**Where.** [`controller/provenance.py`](../test2-freestanding-mujoco/controller/provenance.py#L47 'PLANT_VERSIONS = ("mujoco", "numpy", "onnxruntime")'),
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml "The stand runs agree exactly").

**Done when.**

- `provenance` records, for the plant side and for the programs' Python: operating system and version, machine
  architecture, CPU model, whether the CPU has AVX-512, the Python version, and the versions of NumPy (with its BLAS
  library), SciPy, OpenCV and MuJoCo.
- The docs state which numbers may differ between machines and by how much, from at least the Mac and the Linux CI
  machines, and that verdicts, not trajectories, are what to compare.
- CI compares the scripted pick run with stored end positions within that tolerance, so a change that moves results
  more than the machine difference fails.

## 14. Give each local plant its own name

**State: open.**

**Why it matters.** Starting a local plant first stops any local plant with the same name, and `run_scripted.py`
always names its plant `scripted`. Two scripted runs at the same time, for example in two terminals, therefore stop
each other: the second start shuts down the first run's plant in the middle of its episode. All local plants of one
user share one state folder unless `ROBOT_LOCAL_DIR` is set (`tests/test_strict_episodes.py` gives each episode its
own), and `run.py --pod local` names its plant after the label, so two local model runs with the
same label collide the same way.

**Where.** [`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L53 'name = "scripted"'),
[`plant/localplant.py`](../test2-freestanding-mujoco/plant/localplant.py#L118-L125 'def start(name: str, scenario: str = "pick"'),
[`plant/localplant.py`](../test2-freestanding-mujoco/plant/localplant.py#L34-L37 "def state_dir() -> Path:").

**Done when.**

- `run_scripted.py` gives each run its own plant name (short enough for the Unix socket path limit) and records it in
  `run.json`.
- `localplant.start()` refuses to replace a running plant that another process started, unless asked to.
- A test starts two local plants under different names at once and checks that both answer.

## 15. Test 1 pick referee: check what holds the cube

**State: open.** This is the test 1 half of [section 4](#4-pick-referees-check-that-the-hand-holds-the-cube), whose
test 2 half #24 did.

**Why it matters.** The test 1 referee passes if the cube's bottom is at least 10 cm above the table when the model
stops and again 2 s later. A cube resting on the wrist or wedged against the forearm would pass. The plant reports the
contact force on each right fingertip pad and the palm, but the referee only records it at the end of continuous runs
and does not use it, and turn-based runs record nothing.

**Where.** [`controller/run_episode.py:242-249`](../test1-arms-isaaclab/controller/run_episode.py#L242-L249 "# Referee (ground truth, independent of what the AI"),
[`controller/run_harness.py:151-163`](../test1-arms-isaaclab/controller/run_harness.py#L151-L163 "# Referee: true cube height now and after the robot"),
[`sim/server.py:363-374`](../test1-arms-isaaclab/sim/server.py#L363-L374 "def _touch(self) -> dict | None:").

**Done when.**

- The test 1 referee reads the right-hand touch forces at the start and the end of the 2 s hold, and a new field next
  to `success` also requires the thumb and at least one other part of the right hand above 0.2 N both times, and no
  contact between the cube and the table.
- `success` is unchanged and still replays for every published run.
- The published runs whose referee recorded end-of-run touch forces are re-scored where they can be, and the docs say
  that the others cannot be.

## 16. Stand referee: check the hand above the head

**State: open.**

**Why it matters.** The stand task says "Keep the robot standing on its own two feet for 20 seconds, then raise the
right hand above the head and hold it there for 5 seconds without falling." The referee passes it if the robot is
upright at the end and never fell, and the strict verdict does not cover stand. No published run used the stand task,
but the quickstart and CI use it as their first check, with `tests/stand.py`, which runs for 11 s of robot time,
raises the right arm forward for a moment and never checks whether the hand is above the head. A pass there means the robot did not fall, not that the task was done.

**Where.** [`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L47-L48 'else: # "stand"'),
[`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L86 'STRICT_SCENARIOS = ("pick", "walk", "carry")'),
[`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L32-L33 '"stand": "Keep the robot standing'),
[`tests/stand.py`](../test2-freestanding-mujoco/tests/stand.py).

**Done when.**

- The plant measures the robot time standing before the hand goes up and the longest stretch with the right hand above
  the head while upright.
- A strict stand verdict requires at least 20 s and 5 s, and the original verdict stays as it is.
- The quickstart and CI either run a program that does the whole task or call the current check what it is: a balance
  smoke test.

## 17. Keep local model runs out of `runs/`

**State: open.**

**Why it matters.** `run.py` writes every run folder into `runs/`, the folder of the published runs, whatever the pod,
and has no option to put it elsewhere. A model run with `--pod local` has no sandbox and is not comparable with the
published runs, but it lands next to them, where the tests, the README checks and the log browser read every folder,
and where it is easy to commit by accident. `run_scripted.py` already writes to `runs-local/`, which git ignores.

**Where.** [`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L46 'run = ROOT / "runs" / run_id'),
[`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L33 'ap.add_argument("--out"'),
[`.gitignore`](../.gitignore "test2-freestanding-mujoco/runs-local/").

**Done when.**

- `run.py` takes `--out`, and its default for `--pod local` is `runs-local/`.
- `run.py` refuses to write a local run into `runs/`.
- A test checks both, and [quickstart-local.md](quickstart-local.md) and [adding-a-model.md](adding-a-model.md) say
  where model runs go.
