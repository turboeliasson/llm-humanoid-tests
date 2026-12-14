# Run log format

Every run is a folder under `test1-arms-isaaclab/runs/` or `test2-freestanding-mujoco/runs/`, named
`<YYYYMMDD-HHMMSS>-<label>`. This page lists what each file holds, field by field, with the code that writes it, and
shows how to recompute the README numbers. Code links follow the scheme in
[methodology.md](methodology.md#which-code-made-which-runs): links into the repository show the current code, and
`tools/doc_links.py` checks that each still points at the text in its title.

Times named `started`, `finished`, `t_start`, `last_tool_return` and the `t` of events are Unix timestamps in seconds
on the controller machine. Fields ending in `_s` are durations in seconds, `_m` metres, `_N` newtons.

- [Test 1](#test-1)
- [Test 2](#test-2)
- [Transcripts](#transcripts)
- [Files the code writes that are not published](#files-the-code-writes-that-are-not-published)
- [Recomputing the README numbers](#recomputing-the-readme-numbers)

## Test 1

Two controllers write runs. Turn-based runs come from
[`controller/run_episode.py`](../test1-arms-isaaclab/controller/run_episode.py) (labels `-1`, `-2`, `-1r`, `-1v`).
Continuous runs come from [`controller/run_harness.py`](../test1-arms-isaaclab/controller/run_harness.py) with
[`controller/harness_core.py`](../test1-arms-isaaclab/controller/harness_core.py) (labels `-h1`, `-fullhand-1`,
`-cover-off-N`) and have `"harness": "continuous"`.

### Run folder

| File | Turn-based | Continuous | Written by |
|---|---|---|---|
| `run.json` | yes | yes | see below |
| `step-NN/code.py` | yes | yes | [`run_episode.py:211`](../test1-arms-isaaclab/controller/run_episode.py#L211 '(step_dir / "code.py").write_text(PREAMBLE + code'), [`harness_core.py:68`](../test1-arms-isaaclab/controller/harness_core.py#L68 '(step_dir / "code.py").write_text(PREAMBLE + code') |
| `step-NN/output.txt` | yes | yes | [`run_episode.py:224`](../test1-arms-isaaclab/controller/run_episode.py#L224 '(step_dir / "output.txt").write_text(output)'), [`harness_core.py:80`](../test1-arms-isaaclab/controller/harness_core.py#L80 '(step_dir / "output.txt").write_text(output)') |
| `step-NN/prompt.md` | yes | no | [`run_episode.py:193`](../test1-arms-isaaclab/controller/run_episode.py#L193 '(step_dir / "prompt.md").write_text(prompt)') |
| `step-NN/response.md` | yes | no | [`run_episode.py:204`](../test1-arms-isaaclab/controller/run_episode.py#L204 '(step_dir / "response.md").write_text(reply)') |
| `step-NN/events.jsonl` | yes | not published (the same events are in `run.json`) | [`robot_sdk.py:60-62`](../test1-arms-isaaclab/controller/robot_sdk.py#L60-L62 "def log(kind: str, **data) -> None:") |
| `debrief.md` | one run only | no | [`debrief.py:65-66`](../test1-arms-isaaclab/controller/debrief.py#L65-L66 'out = run_dir / "debrief.md"') |

- `code.py` is the model's code with the SDK import preamble in front of it.
- `output.txt` is the program's standard output. If the program exited with an error, `[stderr]` and its standard
  error follow (in continuous runs only the last 3000 characters of it). A program that ran too long has
  `[timeout after 1800 s]` (turn-based) or `[timeout after 3600 s]` (continuous). This file is untruncated; what the
  model saw was cut as described in [methodology.md](methodology.md#two-ways-the-model-was-run).
- `prompt.md` is the whole user prompt for that turn. The system prompt is not in the run folder; it was
  `prompts/system.md` for every turn-based run ([`run_episode.py:179`](../test1-arms-isaaclab/controller/run_episode.py#L179 'system = (ROOT / "prompts" /')).
- `response.md` is the model's full reply text from the last attempt.
- `debrief.md` (only in `20261103-114356-opus-5.5-xhigh-1`) is a later question to the model about its own run,
  with the model's answer. It is not part of the run.

`test1-arms-isaaclab/runs/` also has `bench-<label>-<round>.log`, the console output of each bench lane whose last line
is the summary printed by [`run_episode.py:253-254`](../test1-arms-isaaclab/controller/run_episode.py#L253-L254 'print(json.dumps({"run": run_id, "status":'), and
`bench-round-N.json`, the collected summaries ([`bench.py:46-55`](../test1-arms-isaaclab/controller/bench.py#L46-L55 "results = {}")).
The two Gemini `agy` logs are empty because those lanes hung.

### `run.json`, top level

| Field | Meaning | Written at |
|---|---|---|
| `id` | Run id, also the folder name | [`run_episode.py:176`](../test1-arms-isaaclab/controller/run_episode.py#L176 'run_id = time.strftime("%Y%m%d-%H%M%S") +'), [`run_harness.py:52`](../test1-arms-isaaclab/controller/run_harness.py#L52 'run_id = time.strftime("%Y%m%d-%H%M%S") +') |
| `task` | Task text given to the model | [`run_episode.py:181`](../test1-arms-isaaclab/controller/run_episode.py#L181 'summary = {"id": run_id, "task": args.task,'), [`run_harness.py:61`](../test1-arms-isaaclab/controller/run_harness.py#L61 'summary = {"id": run_id, "task": args.task,') |
| `model` | Backend spec `backend:model[:effort]`, for example `claude:opus:xhigh`, `codex:gpt-6-astra:xhigh`, `vertex:gemini-4-argon:high` | same |
| `label` | Label part of the id | same |
| `api` | Robot API address on the controller | same |
| `viewer` | Live viewer address | same |
| `harness` | `continuous` (continuous runs only) | [`run_harness.py:62`](../test1-arms-isaaclab/controller/run_harness.py#L62 '"harness": "continuous", "system_prompt":') |
| `system_prompt` | File name of the system prompt (continuous runs only) | [`run_harness.py:62`](../test1-arms-isaaclab/controller/run_harness.py#L62 '"harness": "continuous", "system_prompt":') |
| `max_calls` | Call budget; `1000000000` means no limit (continuous runs only) | [`run_harness.py:63`](../test1-arms-isaaclab/controller/run_harness.py#L63 '"started": time.time(), "max_calls":') |
| `status` | `running`, then `complete` or `failed` (the model printed `TASK_COMPLETE` or `TASK_FAILED`), `out_of_steps` (turn or call budget used up), or `stopped` (ended any other way). Values starting with `aborted:` were added by hand | [`run_episode.py:235-241`](../test1-arms-isaaclab/controller/run_episode.py#L235-L241 'if "TASK_COMPLETE" in output or "TASK_FAILED" in'), [`harness_core.py:62`](../test1-arms-isaaclab/controller/harness_core.py#L62 "_update(run_dir, lambda d:"), [`harness_core.py:95-98`](../test1-arms-isaaclab/controller/harness_core.py#L95-L98 'if "TASK_COMPLETE" in output:'), [`run_harness.py:158-159`](../test1-arms-isaaclab/controller/run_harness.py#L158-L159 'if data["status"] == "running":') |
| `steps` | One entry per turn or tool call, see below | |
| `started` | Start time, taken after the initial reset in continuous runs | [`run_episode.py:182`](../test1-arms-isaaclab/controller/run_episode.py#L182 '"started": time.time()}'), [`run_harness.py:63`](../test1-arms-isaaclab/controller/run_harness.py#L63 '"started": time.time(), "max_calls":') |
| `last_tool_return` | When the last tool call returned (continuous runs only) | [`harness_core.py:99`](../test1-arms-isaaclab/controller/harness_core.py#L99 'd["last_tool_return"] = time.time()') |
| `finished` | When the referee finished. Missing if the controller never got there | [`run_episode.py:251`](../test1-arms-isaaclab/controller/run_episode.py#L251 'summary["finished"] = time.time()'), [`run_harness.py:163`](../test1-arms-isaaclab/controller/run_harness.py#L163 'data["finished"] = time.time()') |
| `video_on_pod` | Path of the MP4 the plant recorded on the GPU machine. Missing in the earliest runs. The videos are not published | [`run_episode.py:187-188`](../test1-arms-isaaclab/controller/run_episode.py#L187-L188 'rec = http("/record", {"action": "start", "name":'), [`run_harness.py:60`](../test1-arms-isaaclab/controller/run_harness.py#L60 'rec = http("/record", {"action": "start", "name":') |
| `max_lift_m` | Highest true cube-bottom height above the table seen after any turn | [`run_episode.py:228`](../test1-arms-isaaclab/controller/run_episode.py#L228 'summary["max_lift_m"] ='), [`harness_core.py:91-92`](../test1-arms-isaaclab/controller/harness_core.py#L91-L92 'if "cube_bottom_above_table_m" in truth:') |
| `min_cover_on_duvet` | Lowest `cover_on_duvet` seen after any call (duvet runs only) | [`harness_core.py:93-94`](../test1-arms-isaaclab/controller/harness_core.py#L93-L94 'if "cover_on_duvet" in truth:') |
| `referee` | The verdict, see below. Missing in runs that were aborted and in all duvet runs | |

`referee` for the cube task ([`run_episode.py:247-249`](../test1-arms-isaaclab/controller/run_episode.py#L247-L249 'summary["referee"] = {"lift_end_m": before,'),
[`run_harness.py:160-162`](../test1-arms-isaaclab/controller/run_harness.py#L160-L162 'data["referee"] = {"lift_end_m": before,')):

| Field | Meaning |
|---|---|
| `lift_end_m` | True cube-bottom height above the table when the model stopped |
| `lift_after_hold_m` | The same after 2 s more of holding the last targets |
| `success` | Both at least 0.10 |
| `ai_claimed_complete` | The run's status was `complete` |
| `touch_at_end_N` | Right-hand pad and palm contact forces at the end (continuous runs only) |
| `parts_in_contact` | Those above 0.2 N (continuous runs only) |

For the duvet task the code would write `cover_on_duvet`, `duvet_center_z`, `success` and `ai_claimed_complete`
([`run_harness.py:142-144`](../test1-arms-isaaclab/controller/run_harness.py#L142-L144 'data["referee"] = {"cover_on_duvet":')); no published run has it.

### `run.json`, each entry of `steps`

| Field | Meaning | Turn-based | Continuous |
|---|---|---|---|
| `n` | Turn or call number, from 1 | yes | yes |
| `status` | `thinking`, `running`, `done`, or `no_code` (no Python block after three attempts). A step left at `thinking` or `running` never finished | yes | yes |
| `t_start` | When the turn started (turn-based) or the call arrived (continuous) | yes | yes |
| `llm_wall_s` | Thinking time, see [methodology.md](methodology.md#timing-numbers) | yes | yes |
| `llm`, `model` | Backend spec and the model name the backend reported | yes | no |
| `input_tokens`, `output_tokens`, `thinking_tokens`, `total_tokens`, `is_error`, `error` | Usage and errors as the backend reported them; which ones appear depends on the backend ([`run_episode.py:97-150`](../test1-arms-isaaclab/controller/run_episode.py#L97-L150 'meta: dict = {"llm": llm}')) | yes | no |
| `llm_retries` | Error text of each failed attempt before the one that counted | when it happened | no |
| `code` | The model's code without the preamble | yes | yes |
| `explanation` | Turn-based: the reply text before the first code fence. Continuous: the `note` argument of the tool call | yes | yes |
| `output` | Same as `output.txt` | yes | yes |
| `exec_wall_s` | Execution time, see [methodology.md](methodology.md#timing-numbers) | yes | yes |
| `sim_time_before`, `sim_time_after` | Plant clock before and after the program, in seconds of robot time | yes | yes |
| `cube_after` | The noisy cube position the robot perceived after the program (`null` in the duvet scene) | yes | yes |
| `truth_after` | Ground truth after the program: `sim_time`, `cube_true`, `cube_bottom_above_table_m` (cube scene) or `sim_time`, `cover_on_duvet`, `extent` (duvet scene) | yes | yes |
| `events` | The step's event log as a list, see below | yes | yes |

Written at [`run_episode.py:194-233`](../test1-arms-isaaclab/controller/run_episode.py#L194-L233 'entry = {"n": n, "status": "thinking",') and
[`harness_core.py:69-99`](../test1-arms-isaaclab/controller/harness_core.py#L69-L99 'entry = {"n": n, "status": "running", "code":').

### Events

One JSON object per line in `events.jsonl`, the same objects in `steps[].events`. Every event has `t` and `kind`
([`robot_sdk.py:60-62`](../test1-arms-isaaclab/controller/robot_sdk.py#L60-L62 "def log(kind: str, **data) -> None:")).

| `kind` | Fields | Written at |
|---|---|---|
| `move_joints` | `n_joints`, `duration` (commanded, s), `wall_s`, `sim_time` after, `cube` (perceived), and for watched moves `intent` and `watchdog` (`{"stopped": false, "checks": k}` or the stop details) | [`robot_sdk.py:114-116`](../test1-arms-isaaclab/controller/robot_sdk.py#L114-L116 'log("move_joints", n_joints=len(clean),'), [`robot_sdk.py:138-140`](../test1-arms-isaaclab/controller/robot_sdk.py#L138-L140 'log("move_joints", n_joints=len(clean),') |
| `watchdog` | `state` (the facts Jev saw), `p_stop`, `wall_s` | [`robot_sdk.py:263`](../test1-arms-isaaclab/controller/robot_sdk.py#L263 'log("watchdog", state=state, p_stop=p,') |
| `jev` | `state`, `questions`, `answers`, `wall_s` for a `jev.ask` call the program made | [`robot_sdk.py:243-244`](../test1-arms-isaaclab/controller/robot_sdk.py#L243-L244 'log("jev", state=state, questions={k: list(v) for') |
| `walk_to` | `x`, `y`, `yaw`, `duration`, `wall_s`, `error` | [`robot_sdk.py:93`](../test1-arms-isaaclab/controller/robot_sdk.py#L93 'log("walk_to", x=x, y=y, yaw=yaw,') |
| anything else | Written by the model's own `log(kind, ...)` calls, for example `hover` or `grasp_plan` | [`robot_sdk.py:60-62`](../test1-arms-isaaclab/controller/robot_sdk.py#L60-L62 "def log(kind: str, **data) -> None:") |

## Test 2

All published runs come from [`controller/run.py`](../test2-freestanding-mujoco/controller/run.py) and
[`controller/core.py`](../test2-freestanding-mujoco/controller/core.py): the November runs from the 0.1.0 version,
the December Astra runs from an earlier form of the current one ([methodology.md](methodology.md#which-code-made-which-runs)).
Scripted runs (hand-written programs, no model, see [quickstart-local.md](quickstart-local.md)) come from
[`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py) in the same format and go
to `runs-local/`, which is not published. Model runs made with the current `run.py` go to `runs/`, even with
`--pod local`.

### Run folder

| File | Meaning | Written by |
|---|---|---|
| `run.json` | See below | |
| `system.md` | The prompt file the run loaded, `prompts/<cond>.md`, unchanged. Not in the published runs | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L50 '(run / "system.md").write_text(system)') |
| `prompt.txt` | The first user message exactly as the adapter sent it. With Claude Code that is `Task: <task>` and the line asking the model to start by observing, because the prompt file went in as the system prompt. The OpenAI-compatible adapter sends the prompt file as a system message, so its `prompt.txt` is the same. Codex has no system prompt option, so there it is a one-line preamble, the prompt file, a `---` line and the task. `provenance.prompt_via` says which. Not in the published runs | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L54 "save_prompt(adapter, session)"), [`adapters/__init__.py`](../test2-freestanding-mujoco/controller/adapters/__init__.py#L72-L79 "def save_prompt(adapter, session: Session)") |
| `agent_transcript.jsonl` | The agent session, in the adapter's format, see [Transcripts](#transcripts) | each adapter's `run()`, for example [`adapters/claude_code.py`](../test2-freestanding-mujoco/controller/adapters/claude_code.py#L34-L36 'with (s.run_dir / "agent_transcript.jsonl").open("w") as out:') |
| `codex.log`, `answer.txt`, `verified.json` | Codex runs only: Codex's standard error, the model's last message, and the model and effort Codex reported using. Not in the published runs | [`adapters/codex.py`](../test2-freestanding-mujoco/controller/adapters/codex.py#L153-L155 'out = folder / "answer.txt"') |
| `traj.npz` | The robot's recorded motion (robot time and full `qpos` every tick), for `--pod local` only; on a pod it stays on the pod. Not in the published runs | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L120-L125 "def traj_path(pod_id: str") |
| `NOTE.md` | Written by hand, only in the two interrupted Astra runs: what happened and why there is no verdict | none |
| `step-NNN/code.py` | The `code` argument of the tool call, exactly as sent (no preamble in test 2) | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L161 '(step_dir / "code.py").write_text(code + "\n")') |
| `step-NNN/output.txt` | Everything the program printed. If it exited with an error, `[error]` and the last 3500 characters of standard error follow; if it ran over 900 s, a `[stopped: ...]` line. Untruncated, and without the `[call n of 60; k left]` line the model saw. Missing for a call that never returned (the last step of the two interrupted Astra runs) | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L174-L175 'output = res["output"]'), [`exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L80-L86 "p = subprocess.run(cmd, capture_output=True") |
| `step-NNN/<k>_<name>.png` | Images the program attached with `robot.show()`, at most 4, also sent to the model | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L176-L178 'for im in res["images"]:'), [`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py#L81-L94 'def show(self, image, name: str = "") -> str:') |

### `run.json`, top level

| Field | Meaning | Written at |
|---|---|---|
| `id` | Run id, also the folder name | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L45 'run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{a.label}"') |
| `name` | Name of the plant instance (sockets `/run/robot/<name>.sock` on a pod). `run.py` uses the label; scripted runs always use `scripted` | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L48 'name = a.label.replace("/", "_")') |
| `pod` | Id of the robot machine, or `local` | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L58-L60 'summary = {"id": run_id, "name": name, "pod": a.pod,') |
| `cond` | Setup: `bare`, `harness` (Harness 1) or `harness2` | same |
| `scenario` | `pick`, `walk`, `carry` (or `stand`) | same |
| `task` | Task text given to the model | same |
| `model` | `model:effort`, for example `opus:xhigh`, `claude-fable-5-2:high` or `gpt-6.3-astra:medium`; `scripted` in scripted runs | same |
| `adapter` | The adapter module that ran the session: `claude_code`, `codex` or `openai_compat`. Not in the published runs | same |
| `session_error` | The error the adapter raised if the session ended abnormally; the referee still ran. Not in the published runs | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L80-L81 "if session_error:") |
| `status` | `running`, then `complete` or `failed` (a program printed `TASK_COMPLETE` or `TASK_FAILED`), `out_of_calls`, or `stopped` (the session ended any other way). `stopped_by_operator` and `cancelled` were added by hand to three published runs | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L157 'lambda d: d.update(status="out_of_calls")'), [`core.py`](../test2-freestanding-mujoco/controller/core.py#L187-L190 'if "TASK_COMPLETE" in output:'), [`run.py`](../test2-freestanding-mujoco/controller/run.py#L78-L79 'if data["status"] == "running":') |
| `steps` | One entry per tool call, see below | |
| `started` | Start time, after the plant was started | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L58-L60 'summary = {"id": run_id, "name": name, "pod": a.pod,') |
| `max_calls` | Call budget | same |
| `provenance` | What the run was made with: commit, file hashes, versions, limits and seed, see [below](#runjson-provenance). Not in the published runs | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L57 'provenance = collect("run.py"'), [`run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L58 'provenance = collect("run_scripted.py"') |
| `programs`, `total_wall_s` | Scripted runs only: the programs in the order they ran, and the wall time from before the plant start to the verdict | [`run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L60 '"model": "scripted", "programs": rel,'), [`run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L85 'data["total_wall_s"]') |
| `last_tool_return` | When the last tool call returned | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L191 'd["last_tool_return"] = time.time()') |
| `referee` | The verdicts and the end state, see below. Missing in the three runs that were stopped or interrupted | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L82 'data["referee"] = referee_record(') |
| `finished` | When the referee finished | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L83 'data["finished"] = time.time()') |
| `llm_wall_s`, `exec_wall_s` | Sums of the per-step values, in seconds | [`run.py`](../test2-freestanding-mujoco/controller/run.py#L84-L85 'data["llm_wall_s"] = round(sum(') |
| `note` | Operator note added by hand (one run) | none |

`referee` ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L62-L71 'record = {"success": ok,'), which writes
the fields that the 0.1.0 `run.py` wrote for the November runs, plus `strict`,
[0.1.0: `controller/run.py:90-93`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/controller/run.py#L90-L93 'data["referee"] = {"success": bool(ok),'); thresholds in
[methodology.md](methodology.md#referee-1)):

| Field | Meaning |
|---|---|
| `success` | The original verdict |
| `upright_at_end` | Not fallen, pelvis up-axis component > 0.95, pelvis height > 0.85 m |
| `falls`, `resets` | Counts for the whole run |
| `first_fall_t` | Robot time of the first fall, or `null` |
| `max_cube_lift_m` | Highest cube-bottom height above z = 1.00 during the run |
| `max_lift_hold_s` | Longest unbroken time with the cube 0.10 m up and the robot upright |
| `leaning_at_end` | Robot parts other than soles and hands touching something, as `"<link> on <geom>"` |
| `pelvis_end`, `cube_end` | True positions at the end |
| `cube_in_bin` | The cube centre is inside the bin box |
| `robot_time_s` | Total robot time of the run, including time before resets |
| `hand_on_furniture_s`, `hand_hits` | Time with a hand on the table or bin, and which hand links touched which geoms. Missing in the eight November referee blocks made before the plant recorded them |
| `ai_claimed_complete` | The status was `complete` |
| `traj_frames` | Number of frames in the trajectory dump |
| `strict` | The strict verdict, for pick, walk and carry. Not in the published runs |

`referee.strict` ([`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L130 "def strict_record(scenario: str"),
rules and thresholds in [strict-referee.md](strict-referee.md)):

| Field | Meaning |
|---|---|
| `version` | Version of the strict rules, 1 |
| `success` | `true` if every rule passed, `false` if any failed, `null` if none failed but one could not be decided |
| `cond` | The setup the referee was told, which decides whether the furniture rule applies |
| `rules` | One entry per rule (`original`, then `held_in_right_hand`, `still_at_end` and `in_target_while_still`, or `released_over_bin`, and in Harness 2 `no_hand_on_furniture`), each `{"ok", "value", "threshold"}` plus `missing` when `ok` is `null` |
| `measured` | Measurements no rule uses, for example `max_pinch_hold_s` for pick, the drop height and speed for carry, and `hand_on_furniture_s` outside Harness 2 |

### `run.json`, each entry of `steps`

| Field | Meaning | Written at |
|---|---|---|
| `n` | Call number, from 1 | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L163 'entry = {"n": n, "status": "running", "note": note,') |
| `status` | `running`, then `done`. `cancelled` was added by hand to the call that was cut off in each interrupted Astra run; that step has no result fields | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L163 'entry = {"n": n, "status": "running", "note": note,'), [`core.py`](../test2-freestanding-mujoco/controller/core.py#L183-L186 's.update(status="done", exec_wall_s=res["exec_wall_s"],') |
| `note` | The `note` argument of the tool call | same |
| `llm_wall_s` | Time from the previous tool return (or `started`) to this call | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L162-L163 'last = state.get("last_tool_return", state["started"])') |
| `t_start` | When the call arrived | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L163 'entry = {"n": n, "status": "running", "note": note,') |
| `exec_wall_s` | Wall time on the robot machine, see [methodology.md](methodology.md#timing-numbers); 0 if the harness itself failed | [`core.py`](../test2-freestanding-mujoco/controller/core.py#L183-L186 's.update(status="done", exec_wall_s=res["exec_wall_s"],'), [`exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L91-L92 'result = json.dumps({"output": out.strip(),') |
| `robot_time_before`, `robot_time_after` | Robot clock before and after the program | same |
| `images` | File names of attached images | same |
| `truth_after` | Ground truth after the program: `pelvis`, `pelvis_up`, `cube`, `cube_bottom_above_table_m`, `fallen_now`, `leaning`, `stats` | same |
| `output_chars` | Length of the untruncated output | same |

`truth_after.stats` holds the running counters `resets`, `falls`, `ticks`, `camera` (pictures taken), `first_fall_t`,
`max_cube_lift`, `max_lift_hold_s`, once a hand has touched furniture `hand_furniture_ticks`, and with the current
plant `max_hand_hold_s` and `max_pinch_hold_s` for the strict verdict
([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L107 'self.stats = {"resets": 0, "falls": 0, "ticks": 0,'),
[`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L177 'self.stats["hand_furniture_ticks"]'),
[`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L249-L253 "held = ok and right and not other and not self.leaning()")).
The rest of the strict measurements (`still_now_s`, `pelvis_last_3s`, the last release and the release over the bin)
are in the plant's final ground truth only, which the referee reads; `truth_after` does not keep them
([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L288 "def strict_truth(self):")).

### `run.json`, `provenance`

Runs made with the current code record what they were made with, at the start of the run, before the first tool call
([`run.py`](../test2-freestanding-mujoco/controller/run.py#L57 'provenance = collect("run.py"'), [`run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py#L58 'provenance = collect("run_scripted.py"'), both through
[`controller/provenance.py`](../test2-freestanding-mujoco/controller/provenance.py)). None of the published runs has this block. Every key is always
there. A value that could not be found out is `null`, and `null_reasons` says why, keyed by the field name or the
file path. File paths are relative to `test2-freestanding-mujoco/`.

| Field | Meaning |
|---|---|
| `format` | Version of this layout, 1 |
| `entry_point` | `run.py` or `run_scripted.py` |
| `git_commit`, `git_dirty` | HEAD of the controller's checkout, and whether it had uncommitted changes. Changes under `runs/` and `runs-local/` do not count |
| `git_changed` | Each uncommitted change as git status code and path, for example `M test2-freestanding-mujoco/harness2/h2.py` or `?? ...` for a new file. At most 200 |
| `seed` | `--seed` of run.py or run_scripted.py, the seed of the plant's noise generator. The default, 0, is what every published run used |
| `seed_plant_reported` | The seed the plant printed in its start line. `null` for plant code from before the `--seed` option |
| `max_calls` | The tool-call budget, or the number of programs in a scripted run |
| `session_timeout_s` | Wall time after which the adapter ends the agent session (`--timeout-h`). `null` in scripted runs |
| `program_robot_s`, `program_wall_s` | Robot seconds and wall seconds one program may use in this setup: `rules(cond)` and `WALL_S` from the plant side's [`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py), the values `plant/exec_code.py` sends to the plant before every program. `null` with the reason for plant code from before that file |
| `walking_policy_allowed` | Whether this setup's programs could switch on the trained walking policy (`rules(cond)` in `plant/setups.py`); only `harness2` can |
| `adapter`, `agent_cli_version` | The adapter module, and what its `cli_version()` printed (`claude --version` or `codex --version`, which make no model call). `null` for `openai_compat`, which has no CLI |
| `adapter_settings` | The adapter's non-secret settings besides `--model` and `--effort`, or `null` for an adapter that reads none. For `openai_compat`: `base_url_host`, `base_url_local` (the server is this machine), `model_sent`, `images`, `extra` (the extra request fields) and `api_key_sent`. Never the key or a hash of it; text that contains the key is replaced by `[REDACTED:api-key]` |
| `prompt_file` | `prompts/<cond>.md`. Its hash is in `sha256`, and the run folder has it as `system.md` |
| `prompt_via` | `system_prompt`: the model got the prompt file as its system prompt (Claude Code's `--system-prompt`, the OpenAI-compatible adapter's system message). `first_message`: there is no system prompt option, so the prompt file is inside the first message (Codex) |
| `first_message_sha256` | SHA-256 of the first user message as sent, which is `prompt.txt` |
| `controller_python` | Python version of the controller |
| `plant_side` | `local`: the plant ran from this checkout and the plant-side values were read here. `pod`: they were read on the pod, from the copies it used |
| `plant_python`, `plant_mujoco`, `plant_numpy`, `plant_onnxruntime` | Versions in the plant's Python |
| `sha256` | SHA-256 of each file, by path, see below. A path ending in `/` is a folder that could not be listed |
| `null_reasons` | Why each `null` is null |

`sha256` has:

- the controller: `controller/core.py`, `controller/referee.py` and the entry script, and for model runs also
  `controller/robot_mcp.py`, `controller/adapters/__init__.py`, the adapter module and the prompt file;
- the plant: `plant/server.py`, `plant/exec_code.py`, `plant/setups.py`, `plant/opclient.py`, `plant/walk/walker.py`,
  the walking policy `plant/walk/policy.onnx` and `policy_spec.json`, `model/scene.mjb` and `model/standing_qpos.npy`,
  and for a local plant `plant/localplant.py`;
- what the programs can import or read: `sdk/robot_sdk.py`, every file in the setup's harness folder (`harness/` or
  `harness2/`; none for bare), `model/kinematics.json` and `model/robot_only.mjb`.

With `--pod local` everything is hashed in this checkout. With a pod, the controller sends `controller/provenance.py`
over SSH and runs it with the plant's Python there. It hashes the synced project folder and the copies the programs
actually see in `/srv/sdk/<cond>`, `/srv/sdk/bare` and `/srv/ai/share`, and reports the pod's versions and limits.
If the pod does not answer, those entries are `null` with the reason and the run goes on. The `.mjb` files are
built, not committed ([quickstart-local.md](quickstart-local.md#2-build-the-robot-model)); their hashes say whether
two runs used the same build.

The seed only feeds the odometry noise
([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L330 "nz = self.rng.normal(0, 1, 3)"), [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L342-L344 '"odometry": {"x": round(')): the same seed
gives the same odometry readings, another seed other readings. The plant draws no other random numbers, so a program
that ignores the odometry should move the robot the same way under any seed. A scripted run with the same seed repeats
exactly apart from its timing fields. [`tests/test_scripted_run.py`](../tests/test_scripted_run.py) checks both on a
short bare program.

The block leaves out the robot programs of a scripted run (they are in `step-NNN/code.py`), the packages in the
programs' own Python (`/srv/aienv` and `/srv/aienv_h` on a pod, `ROBOT_AI_PYTHON` or the controller's Python locally), anything the agent CLI
adds to the prompt itself, and the model's sampling, which is not seeded.

To compare a run with a checkout, file by file:

```
python3 tools/verify_run.py test2-freestanding-mujoco/runs-local/<run id> [--checkout DIR]
```

For each file it prints `same`, `DIFFERS`, `MISSING` or `NEW` (a harness file the run did not have). It also checks
the run folder's `system.md` and `prompt.txt` against the recorded hashes and the seed the plant reported against
the one asked for, and exits with 1 if anything differs. A run without the block, which is every published run, is
reported as "no provenance recorded" and does not fail.

The block of a scripted local run (`run_scripted.py --cond harness --scenario stand tests/stand.py`, seed 0), with
`sha256` cut to 4 of its 19 entries:

```json
"provenance": {
 "format": 1,
 "entry_point": "run_scripted.py",
 "git_commit": "fefb87768343a93ce6bc8d5cef07308463214632",
 "git_dirty": false,
 "git_changed": [],
 "seed": 0,
 "seed_plant_reported": 0,
 "max_calls": 1,
 "session_timeout_s": null,
 "program_robot_s": 300.0,
 "program_wall_s": 900,
 "walking_policy_allowed": false,
 "adapter": null,
 "agent_cli_version": null,
 "adapter_settings": null,
 "prompt_file": null,
 "prompt_via": null,
 "first_message_sha256": null,
 "controller_python": "3.12.13",
 "plant_side": "local",
 "plant_python": "3.12.13",
 "plant_mujoco": "4.0.1",
 "plant_numpy": "2.5.4",
 "plant_onnxruntime": "1.32.0",
 "sha256": {
  "controller/referee.py": "8dcc47aa0b71557719abd567516882a1d2240afc81842bdddb8f92fc33f2d809",
  "harness/h2.py": "cd37be1c0f87d8e04d796cb5c93f92e55d430902e3ab6ec25aa6972086600004",
  "model/scene.mjb": "fba281497cf30af0ddab7ef6c037e8412eb85a417ab7db4ae1592ad48f3ef1de",
  "plant/setups.py": "42dd074896ebdba4133cd9dfdd6e20018ae6d3cdd53d002eed641cb6c059f68f"
 },
 "null_reasons": {
  "adapter": "scripted run: no model, no agent CLI and no prompt",
  "adapter_settings": "scripted run: no model, no agent CLI and no prompt",
  "agent_cli_version": "scripted run: no model, no agent CLI and no prompt",
  "first_message_sha256": "scripted run: no model, no agent CLI and no prompt",
  "prompt_file": "scripted run: no model, no agent CLI and no prompt",
  "prompt_via": "scripted run: no model, no agent CLI and no prompt",
  "session_timeout_s": "scripted run: no model, no agent CLI and no prompt"
 }
}
```

## Transcripts

**Test 2** runs have `agent_transcript.jsonl`, one JSON object per line, in the format of the adapter that ran the
session.

*Claude Code* (every Opus and Fable run): the standard output of `claude -p --output-format stream-json --verbose`
([`adapters/claude_code.py`](../test2-freestanding-mujoco/controller/adapters/claude_code.py#L30-L36 'cmd = ["claude", "-p", "--input-format", "stream-json",')).
The published files contain these `type` values:

| `type` | What it is |
|---|---|
| `system` | `subtype` `init` lists the session's tools (only `mcp__robot__run_robot_code`), the model and the working folder. `hook_started` and `hook_response` record a session-start hook; its output is `{}` in every published run, so it added nothing to the context. `thinking_tokens` events report thinking progress as token estimates |
| `assistant` | One content block per line: `thinking` (the text is empty, only a signature is kept, so the reasoning itself is not readable), `text`, or `tool_use` with the `code` and `note` the model sent |
| `user` | `tool_result` blocks: the text the tool returned, followed by any images as base64 PNG |
| `rate_limit_event` | Subscription rate-limit status at that moment |
| `tool_progress` | Progress pings while a tool call runs |
| `result` | Final line: `num_turns`, `duration_ms`, `duration_api_ms`, `usage`, `total_cost_usd` (the CLI's own estimate) and more. Missing in `h2-carry-fable-1`, which was stopped by hand |

To list the programs in order: read every `assistant` line, keep the `tool_use` blocks and print `input.code`. They
match `step-NNN/code.py`.

*Codex* (the Astra runs): the `codex exec --json` event stream. The published files contain `thread.started`,
`turn.started`, `item.started`, `item.completed` and `turn.completed` events, and the items are the model's messages
(`agent_message`) and the tool calls (`mcp_tool_call`, with the arguments and, when it completed, the result). Codex
does not put the model's reasoning in this stream. In the two interrupted runs the file ends with the call that never
returned. `tests/test_run_structure.py` checks these files against the step folders.

*OpenAI-compatible adapter* (no published run): the adapter's own record, format `openai-compat-chat/1`. Its docstring
describes every line type ([`adapters/openai_compat.py`](../test2-freestanding-mujoco/controller/adapters/openai_compat.py#L49 'The transcript, agent_transcript.jsonl (format "openai-compat-chat/1")')),
and [adding-a-model.md](adding-a-model.md#the-transcript) summarises it.

**Test 1** continuous runs would have the same file
([`run_harness.py:72`](../test1-arms-isaaclab/controller/run_harness.py#L72 'transcript = run / "agent_transcript.jsonl"')): stream-json for Claude,
`codex exec --json` output for Codex, and for Vertex one line per model call with `meta` and `response` cut to 20,000
characters ([`run_harness.py:118`](../test1-arms-isaaclab/controller/run_harness.py#L118 'out.write(json.dumps({"meta": meta, "response": data})[:20000] + "\n")')).
None of the continuous test 1 run folders contains it. Turn-based runs have no session; `prompt.md` and `response.md`
per step are the whole exchange.

## Files the code writes that are not published

- `system.md` in each run folder, a copy of the system prompt
  ([`run_episode.py:180`](../test1-arms-isaaclab/controller/run_episode.py#L180 '(run / "system.md").write_text(system)'),
  [`run_harness.py:56`](../test1-arms-isaaclab/controller/run_harness.py#L56 '(run / "system.md").write_text(system)'),
  [`run.py`](../test2-freestanding-mujoco/controller/run.py#L50 '(run / "system.md").write_text(system)')), and in test 2
  `prompt.txt`, the first message as sent. The Codex adapter wrote `prompt.txt` for the Astra runs; `run.py` now
  writes it for every adapter. [astra-6.3-effort-sweep.md](astra-6.3-effort-sweep.md#same-prompt-for-every-run) gives
  the hashes of the left-out Astra copies.
- The Codex adapter's `codex.log`, `answer.txt` and `verified.json` for the Astra runs.
- Test 1 continuous `agent_transcript.jsonl` and `step-NN/events.jsonl`.
- Test 1 plant session logs, one line per request with the gap since the previous reply
  ([`sim/server.py:309-311`](../test1-arms-isaaclab/sim/server.py#L309-L311 "log_dir = Path(args_cli.log_dir)"),
  [`sim/server.py:586-593`](../test1-arms-isaaclab/sim/server.py#L586-L593 "self.last_reply_wall = time.time()")), and the MP4 recordings.
- Test 2 trajectory dumps, `/srv/out/<run id>/traj.npz` on the pod (robot time and full `qpos` every tick,
  [`core.py`](../test2-freestanding-mujoco/controller/core.py#L120-L125 "def traj_path(pod_id: str"),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L477-L481 'if o == "dump":')). Without them the cube's
  path cannot be checked after the fact. [strict-referee.md](strict-referee.md) leaves six published passes undecided
  because what they recorded is not enough. Local runs keep `traj.npz` in the run folder.
- Test 2 per-step result files on the robot machine
  ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L35-L37 'res_dir = (Path(LOCAL) / "results" if LOCAL'),
  [`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L93 "res_file.write_text(result)")) and the Jev proxy log
  ([`controller/jev_proxy.py`](../test2-freestanding-mujoco/controller/jev_proxy.py#L20 'LOG = Path(__file__).resolve().parent.parent / "runs"')).

## Recomputing the README numbers

Run this from the repository root with any Python 3. It reads only `run.json` files.

```python
import json, pathlib

def minutes(s):
    return round(s / 60, 1)

print("Test 1")
for run in sorted(pathlib.Path("test1-arms-isaaclab/runs").glob("2026*/run.json")):
    r = json.loads(run.read_text())
    st = r["steps"]
    end = r.get("last_tool_return") or r.get("finished")  # continuous runs have last_tool_return
    wall = minutes(end - r["started"]) if end else None
    think = minutes(sum(s.get("llm_wall_s") or 0 for s in st))
    sim_start = st[0]["sim_time_before"]
    sim_end = st[-1].get("sim_time_after") or sim_start
    ref = r.get("referee") or {}
    print(f'{r["id"]:44} {r["status"][:20]:20} pass={ref.get("success")} programs={len(st):2} '
          f'wall={wall} min think={think} min robot={sim_end - sim_start:.1f} s (clock at end {sim_end:.1f} s)')

print("Test 2")
for run in sorted(pathlib.Path("test2-freestanding-mujoco/runs").glob("2026*/run.json")):
    r = json.loads(run.read_text())
    ref = r.get("referee") or {}
    wall = minutes(r["last_tool_return"] - r["started"])
    print(f'{r["id"]:40} pass={ref.get("success")} wall={wall} min falls={ref.get("falls")} '
          f'resets={ref.get("resets")} robot={ref.get("robot_time_s")} s calls={len(r["steps"])}')
```

Output on the published logs:

```text
Test 1
20261103-114356-opus-5.5-xhigh-1             complete             pass=True programs= 9 wall=27.2 min think=20.6 min robot=26.8 s (clock at end 28.3 s)
20261103-114358-astra-xhigh-1                failed               pass=False programs=20 wall=49.2 min think=40.2 min robot=52.9 s (clock at end 54.4 s)
20261103-114400-gemini-4-argon-high-1        aborted: agy hung on pass=None programs= 2 wall=None min think=5.4 min robot=0.0 s (clock at end 1.5 s)
20261103-120604-gemini-4-argon-high-1r       aborted: agy hung ag pass=None programs= 2 wall=None min think=3.8 min robot=0.0 s (clock at end 1.5 s)
20261103-123405-opus-5.5-xhigh-2             complete             pass=True programs= 9 wall=41.1 min think=26.0 min robot=83.3 s (clock at end 114.1 s)
20261103-123407-astra-xhigh-2                failed               pass=False programs=20 wall=56.9 min think=37.9 min robot=128.2 s (clock at end 185.1 s)
20261103-125650-gemini-4-argon-high-1v       complete             pass=True programs=14 wall=94.7 min think=47.7 min robot=106.4 s (clock at end 110.4 s)
20261103-132659-opus-5.5-xhigh-h1            complete             pass=True programs=19 wall=21.6 min think=14.4 min robot=23.2 s (clock at end 28.7 s)
20261103-133152-astra-xhigh-h1               complete             pass=True programs=38 wall=40.9 min think=31.6 min robot=38.7 s (clock at end 40.2 s)
20261103-141414-gemini-4-argon-high-h1       out_of_steps         pass=False programs=40 wall=58.8 min think=31.5 min robot=10.0 s (clock at end 11.5 s)
20261103-145529-opus-5.5-xhigh-fullhand-1    complete             pass=True programs=24 wall=27.1 min think=19.4 min robot=22.4 s (clock at end 27.9 s)
20261103-165732-opus-5.5-xhigh-cover-off-1   aborted: arms/torso  pass=None programs=18 wall=35.8 min think=29.9 min robot=8.3 s (clock at end 10.8 s)
20261103-174537-opus-5.5-xhigh-cover-off-2   aborted: the pod rea pass=None programs=18 wall=42.3 min think=24.7 min robot=26.5 s (clock at end 37.0 s)
20261103-183803-opus-5.5-xhigh-cover-off-3   failed               pass=None programs=33 wall=70.4 min think=43.4 min robot=115.0 s (clock at end 124.0 s)
20261103-194030-opus-5.5-xhigh-cover-off-4   running              pass=None programs=53 wall=66.3 min think=52.0 min robot=77.0 s (clock at end 192.3 s)
Test 2
20261115-192310-bare-pick-opus-1         pass=True wall=16.9 min falls=0 resets=2 robot=41.82 s calls=21
20261115-192314-bare-walk-opus-1         pass=True wall=48.8 min falls=1 resets=22 robot=416.78 s calls=40
20261115-194710-harness-pick-opus-1      pass=True wall=2.2 min falls=0 resets=0 robot=32.02 s calls=9
20261115-194715-harness-walk-opus-1      pass=True wall=12.7 min falls=3 resets=3 robot=543.76 s calls=24
20261115-195058-harness-carry-opus-1     pass=False wall=33.2 min falls=10 resets=13 robot=2342.36 s calls=57
20261115-201514-bare-carry-opus-1        pass=True wall=54.5 min falls=2 resets=19 robot=464.5 s calls=48
20261115-211818-h2-carry-fable-1         pass=None wall=21.0 min falls=None resets=None robot=None s calls=25
20261115-211824-h2-pick-fable-1          pass=True wall=0.7 min falls=0 resets=0 robot=22.5 s calls=3
20261115-211929-h2-walk-fable-1          pass=False wall=10.6 min falls=0 resets=0 robot=373.6 s calls=22
20261115-214114-h2-pick-fable-2          pass=True wall=1.0 min falls=0 resets=0 robot=38.74 s calls=4
20261115-214121-h2-carry-fable-2         pass=True wall=11.2 min falls=0 resets=1 robot=441.4 s calls=22
20261211-215222-astra63-carry-low        pass=True wall=3.4 min falls=0 resets=0 robot=103.16 s calls=14
20261211-215243-astra63-carry-medium     pass=True wall=1.8 min falls=0 resets=0 robot=54.4 s calls=6
20261211-215305-astra63-carry-high       pass=True wall=3.6 min falls=0 resets=0 robot=108.34 s calls=15
20261211-215451-astra63-carry-xhigh      pass=True wall=4.9 min falls=0 resets=0 robot=93.9 s calls=18
20261211-215555-astra63-carry-max        pass=True wall=3.5 min falls=0 resets=0 robot=73.06 s calls=10
20261211-215700-astra63-carry-ultra      pass=None wall=8.9 min falls=None resets=None robot=None s calls=32
20261211-220049-astra63-carry-persistent pass=None wall=5.1 min falls=None resets=None robot=None s calls=12
```

Where each README number comes from:

| README | Run | Fields |
|---|---|---|
| Test 1: Opus passed 3 of 3 | `opus-5.5-xhigh-1`, `-2`, `-h1` | `referee.success`. The whole-hand run `opus-5.5-xhigh-fullhand-1` also passed and is not counted |
| Test 1: fastest Opus run 21.6 min, 19 programs, 14 min thinking | `opus-5.5-xhigh-h1` | `last_tool_return - started`, `len(steps)`, sum of `llm_wall_s` |
| Test 1: "23 seconds of robot motion" (29 before 0.2.0) | `opus-5.5-xhigh-h1` | last `sim_time_after` minus first `sim_time_before` (23.2). `steps[-1].sim_time_after` alone gives the 28.7 the README used to show |
| Test 1: Astra failed twice, then passed in 41 min | `astra-xhigh-1`, `-2`, `-h1` | `referee.success`; `last_tool_return - started` of `-h1` |
| Test 1: Gemini passed once in 95 min | `gemini-4-argon-high-1v` | `finished - started` (turn-based). Timing inflated, see [methodology.md](methodology.md#timing-numbers) |
| Test 1: Gemini ran out of calls on v2 | `gemini-4-argon-high-h1` | `status` = `out_of_steps` |
| Test 1: duvet, 70 minutes, lowest 97%, 100% at the end; never below 93% | `opus-5.5-xhigh-cover-off-3`, all four `cover-off` runs | `last_tool_return - started`; `min_cover_on_duvet` (0.969) and the last step's `truth_after.cover_on_duvet` (1.0); the lowest `min_cover_on_duvet` of the four (0.932) |
| Test 2 table, each cell | the run with that setup, task and model | `referee.success`, `last_tool_return - started`, `referee.falls`, `referee.resets` |
| Test 2: Harness 2 walk stopped about 15 cm short | `h2-walk-fable-1` | `referee.pelvis_end[0]` = -0.1535 against the 0.15 limit |
| Test 2: bare carry threw the cube | `bare-carry-opus-1` | `referee.max_cube_lift_m` = 0.7542 with `pelvis_end` near the start |
| Test 2: Astra effort table (pass, wall time, robot time, programs) | `astra63-carry-<effort>` | `referee.success`, `last_tool_return - started`, `referee.robot_time_s`, `len(steps)`. Ultra and persistent have no referee block; [astra-6.3-effort-sweep.md](astra-6.3-effort-sweep.md) takes their numbers from the last finished step, and `tools/effort_sweep.py` makes that table |

Two more checks used in [methodology.md](methodology.md):

```python
import json, pathlib, statistics
# Test 1 vision noise: perceived cube position minus true position, per axis, over all steps of a run.
for run in sorted(pathlib.Path("test1-arms-isaaclab/runs").glob("2026*/run.json")):
    r = json.loads(run.read_text())
    d = [c - t for s in r["steps"] if s.get("cube_after") and (s.get("truth_after") or {}).get("cube_true")
         for c, t in zip(s["cube_after"], s["truth_after"]["cube_true"])]
    if len(d) > 6:
        print(r["id"], round(statistics.pstdev(d) * 1000, 2), "mm")
```

```text
20261103-114356-opus-5.5-xhigh-1 4.95 mm
20261103-114358-astra-xhigh-1 5.11 mm
20261103-123405-opus-5.5-xhigh-2 4.08 mm
20261103-123407-astra-xhigh-2 5.18 mm
20261103-125650-gemini-4-argon-high-1v 5.3 mm
20261103-132659-opus-5.5-xhigh-h1 2.06 mm
20261103-133152-astra-xhigh-h1 2.48 mm
20261103-141414-gemini-4-argon-high-h1 2.29 mm
20261103-145529-opus-5.5-xhigh-fullhand-1 2.24 mm
```
