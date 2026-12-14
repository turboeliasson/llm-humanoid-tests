# Open questions and future work

Twelve gaps found while documenting the method, each written so it can be filed as an issue as it stands. They come
from the code and the published logs; [methodology.md](methodology.md) has the background. None of them is done.

1. [Repeat every cell and record the seeds](#1-repeat-every-cell-and-record-the-seeds)
2. [Run every model in every setup at matched settings](#2-run-every-model-in-every-setup-at-matched-settings)
3. [Carry referee: require a carried cube and count furniture contact](#3-carry-referee-require-a-carried-cube-and-count-furniture-contact)
4. [Pick referees: check that the hand holds the cube](#4-pick-referees-check-that-the-hand-holds-the-cube)
5. [Walk referee: check the three seconds of standing still](#5-walk-referee-check-the-three-seconds-of-standing-still)
6. [Add a cold-start prompt](#6-add-a-cold-start-prompt)
7. [Freeze and record the code and settings of every run](#7-freeze-and-record-the-code-and-settings-of-every-run)
8. [One definition for each timing number](#8-one-definition-for-each-timing-number)
9. [Publish the missing run files](#9-publish-the-missing-run-files)
10. [Make the bare setup match its prompt](#10-make-the-bare-setup-match-its-prompt)
11. [Run test 1 programs in a sandbox](#11-run-test-1-programs-in-a-sandbox)
12. [Close the test 2 sandbox gaps](#12-close-the-test-2-sandbox-gaps)

---

## 1. Repeat every cell and record the seeds

**Status:** partly done. Test 2 takes `--seed` and records it in `run.json`; test 1 has no seed option, and no cell has repeat runs yet.

**Why it matters.** Every cell in the README tables is one run, except Harness 2 pick with two. One pass or one fail
says little about how often a model succeeds. Both plants seed their noise with 0, but the noise a run sees depends on
how many observations came before, and the seed is not written to the run log.

**Where.** [test 1 `sim/server.py:308`](../test1-arms-isaaclab/sim/server.py#L308),
[test 2 `plant/server.py:98`](../test2-freestanding-mujoco/plant/server.py#L98),
[test 2 `controller/run.py:33-42`](../test2-freestanding-mujoco/controller/run.py#L33-L42) (no seed option).

**Done when.**

- Both plants take a `--seed` option and every `run.json` records it.
- Each published cell has at least five runs with different seeds.
- The README tables show passes out of runs (for example "3 of 5") and say how many runs each cell has.

## 2. Run every model in every setup at matched settings

**Why it matters.** The README says the test 2 table is not a model comparison, and it is not: Opus ran only in bare
and Harness 1 at effort `xhigh`, Fable only in Harness 2 at `high` (`model` in each `run.json`). In test 1 the three
models ran through different wrappers (Claude Code, Codex, `agy`, a plain Vertex call), and the prompt version changed
between rounds.

**Where.** [test 2 `controller/run.py:38-39`](../test2-freestanding-mujoco/controller/run.py#L38-L39),
[test 1 `controller/bench.py:21-26`](../test1-arms-isaaclab/controller/bench.py#L21-L26),
[test 1 `controller/run_episode.py:91-151`](../test1-arms-isaaclab/controller/run_episode.py#L91-L151).

**Done when.**

- Every model in a comparison has runs in every setup and task of that comparison, with the same prompt version.
- Effort or thinking settings are matched, or each model's highest setting is used and the table says so.
- `run.json` records the CLI or API version next to the model id.

## 3. Carry referee: require a carried cube and count furniture contact

**Why it matters.** The carry referee passes if the cube ends in the bin and the robot is upright. The bare carry pass
threw the cube from where the robot started: `max_cube_lift_m` is 0.7542 and the pelvis ended at (-0.0068, -0.001),
1.3 m from the bin (`runs/20261115-201514-bare-carry-opus-1/run.json`). The Harness 2 prompt says the referee measures
hand contact with furniture, and the Harness 2 carry pass had a hand on the furniture for 11.1 s, but contact does
not affect the verdict.

**Where.** [`controller/referee.py:41-42`](../test2-freestanding-mujoco/controller/referee.py#L41-L42),
[`plant/server.py:169-187`](../test2-freestanding-mujoco/plant/server.py#L169-L187),
[`plant/server.py:297`](../test2-freestanding-mujoco/plant/server.py#L297),
[`prompts/harness2.md:46`](../test2-freestanding-mujoco/prompts/harness2.md#L46).

**Done when.**

- The plant records, per tick, whether the cube touches a hand pad, and where the cube was when the last hand contact
  ended.
- A new `referee.strict_success` for carry also requires that the last hand contact ended with the cube centre inside
  the bin's 0.40 m footprint and no more than 0.25 m above the bin floor.
- `hand_on_furniture_s` is shown next to the verdict in the README, and either counts against a pass or the Harness 2
  prompt stops saying the referee measures it.
- The old `success` stays, so old and new runs remain comparable.

## 4. Pick referees: check that the hand holds the cube

**Why it matters.** Test 1 passes if the cube's bottom is 10 cm above the table now and after 2 more seconds. Test 2
counts any 2 s with the cube 10 cm up and the pelvis upright. Neither checks what holds the cube, so a cube resting on
a forearm or wedged against the body would pass. Test 2 checks leaning only at the end, not during the hold.

**Where.** [test 1 `controller/run_episode.py:242-249`](../test1-arms-isaaclab/controller/run_episode.py#L242-L249),
[test 1 `controller/run_harness.py:151-163`](../test1-arms-isaaclab/controller/run_harness.py#L151-L163),
[test 2 `plant/server.py:184-188`](../test2-freestanding-mujoco/plant/server.py#L184-L188),
[test 2 `controller/run.py:82-83`](../test2-freestanding-mujoco/controller/run.py#L82-L83).

**Done when.**

- Test 2's hold counter also requires the cube to touch the thumb pad and at least one finger pad, to touch nothing
  else, and the robot to have no leaning contact, on every tick of the hold.
- Test 1's referee reads the right-hand touch forces at the start and end of the 2 s hold and requires the thumb and
  at least one finger above 0.2 N both times.
- Both are new fields next to the old verdict, and the docs give the thresholds with file and line.

## 5. Walk referee: check the three seconds of standing still

**Why it matters.** The walk task says "then stand still on its own feet for at least 3 seconds". The referee only
checks the final pelvis position, uprightness and leaning. A robot that is still drifting at the end can pass.

**Where.** [`controller/core.py:28-29`](../test2-freestanding-mujoco/controller/core.py#L28-L29),
[`controller/referee.py:38-40`](../test2-freestanding-mujoco/controller/referee.py#L38-L40),
[`plant/server.py:149-187`](../test2-freestanding-mujoco/plant/server.py#L149-L187).

**Done when.**

- The plant tracks how long the pelvis has moved slower than 0.05 m/s horizontally with both soles loaded.
- The walk referee also requires at least 3 s of that at the end, inside the target area.
- The old verdict is kept, and the three published walk runs are re-checked if their logs allow it, or the README
  says they cannot be.

## 6. Add a cold-start prompt

**Why it matters.** Every test 1 prompt gives the joint values of NVIDIA's scripted pinch, and v2 adds results and
lessons from earlier runs of the same task. The test 2 harness skills were developed against the same scenes they are
tested on. No run shows what a model does with only the robot's description and the task.

**Where.** [`prompts/system.md:46`](../test1-arms-isaaclab/prompts/system.md#L46),
[`prompts/system_v2.md:42-59`](../test1-arms-isaaclab/prompts/system_v2.md#L42-L59),
[`prompts/system_v3_fullhand.md:58-81`](../test1-arms-isaaclab/prompts/system_v3_fullhand.md#L58-L81),
[test 2 `tests/`](../test2-freestanding-mujoco/tests/),
[test 2 `harness2/h2.py:935`](../test2-freestanding-mujoco/harness2/h2.py#L935).

**Done when.**

- A new test 1 prompt file with the same SDK description but no demo joint values, earlier results or lessons, and
  runs with it for each model.
- For test 2, a scene variant with the cube and bin moved, so harness defaults tuned to the published scene do not
  apply, and runs in it.
- The README says which prompt and scene every result used.

## 7. Freeze and record the code and settings of every run

**Status:** done for test 2 (`provenance` in `run.json`, see [run-format.md](run-format.md#runjson-provenance)); test 1 is not done.

**Why it matters.** The code changed under runs. In test 1 the SDK changed during three v1 runs and inflated their
timing. In test 2 Harness 2 was fixed between the first and second Fable runs (the note in
`runs/20261115-211818-h2-carry-fable-1/run.json`; `h2-pick-fable-1`'s cube finder output lacks the `surface_z` key the
published harness returns), and the referee gained fields. The test 1 vision noise was about 5 mm in v1 runs and about
2 mm in v2 runs, set by a launch flag that no log records.

**Where.** [test 1 `controller/run_harness.py:52-65`](../test1-arms-isaaclab/controller/run_harness.py#L52-L65),
[test 1 `controller/run_episode.py:176-184`](../test1-arms-isaaclab/controller/run_episode.py#L176-L184),
[test 1 `sim/server.py:29-39`](../test1-arms-isaaclab/sim/server.py#L29-L39),
[test 2 `controller/run.py:44-54`](../test2-freestanding-mujoco/controller/run.py#L44-L54).

**Done when.**

- Every `run.json` records the git commit, whether the tree had uncommitted changes, and a SHA-256 of each prompt,
  SDK, harness and plant file the run used.
- The plants report their launch arguments (for example through `info`) and the controller stores them, along with
  its own arguments such as `--notes` and `--images`.
- The controllers copy the system prompt, SDK and harness into the run folder at the start, as the test 1 README
  already suggests.

## 8. One definition for each timing number

**Why it matters.** "Wall time" is `finished - started` for turn-based test 1 runs and `last_tool_return - started`
elsewhere. "Thinking time" in continuous runs includes CLI, MCP and rate-limit overhead, and in turn-based runs it
leaves out retried calls. The test 1 robot clock is never reset, so the README's "29 seconds of robot motion" for the
fastest Opus run includes 5.5 s from before the run (the run moved the robot for 23.2 s). Three test 1 runs have
inflated robot and execution times, and one of them is the Gemini pass in the README.

**Where.** [test 1 `controller/run_episode.py:198-205`](../test1-arms-isaaclab/controller/run_episode.py#L198-L205),
[test 1 `controller/harness_core.py:64-70`](../test1-arms-isaaclab/controller/harness_core.py#L64-L70),
[test 2 `controller/core.py:98-99`](../test2-freestanding-mujoco/controller/core.py#L98-L99),
[test 1 `sim/server.py:501-519`](../test1-arms-isaaclab/sim/server.py#L501-L519).

**Done when.**

- Every run records the same end mark and robot time measured from its own start.
- Thinking time is split into the model's own time (from transcript or API timings) and harness overhead.
- The README numbers are regenerated with the script in [run-format.md](run-format.md#recomputing-the-readme-numbers),
  and the three inflated runs are marked wherever their times appear.

## 9. Publish the missing run files

**Why it matters.** The code writes files that are not in the repo: `system.md` in every run folder, the agent
transcript and `events.jsonl` of every continuous test 1 run, and the test 2 trajectory dumps. Without the
transcripts, nobody can check what the continuous test 1 models were told in their first message; without the
trajectories, the cube's path cannot be re-scored by a stricter referee. None of the four duvet runs has a referee
block.

**Where.** [test 1 `controller/run_episode.py:180`](../test1-arms-isaaclab/controller/run_episode.py#L180),
[test 1 `controller/run_harness.py:56`](../test1-arms-isaaclab/controller/run_harness.py#L56),
[test 1 `controller/run_harness.py:72`](../test1-arms-isaaclab/controller/run_harness.py#L72),
[test 2 `controller/run.py:49`](../test2-freestanding-mujoco/controller/run.py#L49),
[test 2 `controller/run.py:75-76`](../test2-freestanding-mujoco/controller/run.py#L75-L76).

**Done when.**

- Files that still exist are added to their run folders unedited.
- Each run folder with lost files has a `NOTES.md` that lists them.
- A small script lists the files each run type must have, and new runs that miss one are not merged.
- Future test 2 runs save at least the cube and pelvis tracks in the run folder.

## 10. Make the bare setup match its prompt

**Done.** The plant refuses `robot.locomotion()` outside Harness 2, and bare gets the 180 s its prompt always said; no prompt changed.

**Why it matters.** The bare prompt says there is no walking controller and that a program gets 180 s of robot time.
The bare SDK has `robot.locomotion()`, which turns on the trained walking policy, and the plant accepts it from any
setup. Every setup gets 300 s. The published bare runs never call `locomotion`, but nothing stops a future run from
doing it and being reported as "nothing trained".

**Where.** [`sdk/robot_sdk.py:137-147`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L137-L147),
[`plant/server.py:321-330`](../test2-freestanding-mujoco/plant/server.py#L321-L330),
[`plant/exec_code.py:59`](../test2-freestanding-mujoco/plant/exec_code.py#L59),
[`prompts/bare.md:3-9`](../test2-freestanding-mujoco/prompts/bare.md#L3-L9).

**Done when.**

- The plant refuses `loco` in bare runs, or counts the ticks locomotion was on and the bare referee fails any run
  where it was.
- The bare budget in the code and in the prompt agree, with the prompt change as a new prompt version.

## 11. Run test 1 programs in a sandbox

**Why it matters.** In test 1 the model's programs run on the controller machine as the operator's own user, with the
operator's environment variables, file system and network. The SDK reads the TypeSafe key in the same process, and the
plant's HTTP API, which has no authentication, includes ground truth and reset. Only the prompt keeps a program away
from them.

**Where.** [`controller/run_episode.py:215-220`](../test1-arms-isaaclab/controller/run_episode.py#L215-L220),
[`controller/harness_core.py:73-76`](../test1-arms-isaaclab/controller/harness_core.py#L73-L76),
[`controller/robot_sdk.py:201-209`](../test1-arms-isaaclab/controller/robot_sdk.py#L201-L209),
[`sim/server.py:681`](../test1-arms-isaaclab/sim/server.py#L681).

**Done when.**

- Programs run as a separate user or in a container, with an environment that holds only the robot address.
- Jev is reached through a proxy, as in test 2, so no key is visible to the program.
- `/truth`, `/reset` and `/record` are only on an interface the program cannot reach.
- A smoke test, like test 2's [`pod/smoke.sh`](../test2-freestanding-mujoco/pod/smoke.sh), shows that a program can do
  none of these.

## 12. Close the test 2 sandbox gaps

**Why it matters.** All runs on a machine share the `ai` user, every robot socket is world-writable, and step results
with ground truth are written without restrictive permissions. A program could read another run's files, command
another run's robot, or leave a background process that steps the robot while the model thinks. There is no network
isolation. In the harness setups MuJoCo is installed and `robot_only.mjb` is readable, so a program could simulate
the robot itself. The published programs show none of this, but the setup allows it. Details are in
[SECURITY.md](../SECURITY.md).

**Where.** [`plant/exec_code.py:26-28`](../test2-freestanding-mujoco/plant/exec_code.py#L26-L28),
[`plant/exec_code.py:47-58`](../test2-freestanding-mujoco/plant/exec_code.py#L47-L58),
[`plant/server.py:414`](../test2-freestanding-mujoco/plant/server.py#L414),
[`pod/install.sh:12`](../test2-freestanding-mujoco/pod/install.sh#L12),
[`pod/setup.sh:13-15`](../test2-freestanding-mujoco/pod/setup.sh#L13-L15).

**Done when.**

- Each run has its own user or container, and its robot socket is mode 0600 for that user.
- The results folder is closed to the program's user.
- Each program runs in its own process group, and the whole group is killed when it ends.
- Outbound network is blocked except for the Jev proxy.
- Harness programs get kinematics without a dynamic robot model they can step, or the docs state plainly that they
  can.
- [`pod/smoke.sh`](../test2-freestanding-mujoco/pod/smoke.sh) checks each of these.
