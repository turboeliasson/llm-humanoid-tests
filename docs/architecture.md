# Architecture

How the pieces of each test talk to each other. For what each piece decides (limits, thresholds, timing), see
[methodology.md](methodology.md). For the files they write, see [run-format.md](run-format.md).

Both tests have the same shape: a controller on one machine runs the model, the model's programs drive a simulated
robot through a narrow interface, and after the model stops, the controller reads ground truth and decides pass or
fail. They differ in where the model's code runs.

## Test 1: arms and hands in Isaac Lab

```mermaid
flowchart LR
  subgraph ctl["Controller machine"]
    RUN["run_episode.py or run_harness.py"]
    LLM["Model CLI or API"]
    MCP["robot_mcp.py and harness_core.py"]
    PROG["AI program with robot_sdk.py and kin.py"]
  end
  subgraph gpu["GPU machine"]
    SRV["sim/server.py HTTP API"]
    SIM["Isaac Lab and Newton physics"]
  end
  JEV["Jev on the TypeSafe API"]
  RUN -->|prompt| LLM
  LLM -->|tool call| MCP
  MCP -->|subprocess| PROG
  RUN -->|subprocess in turn-based runs| PROG
  PROG -->|HTTP over SSH tunnel| SRV
  PROG -->|watchdog and jev.ask| JEV
  SRV --> SIM
  RUN -->|truth and hold for the referee| SRV
```

The pieces:

- **Plant** ([`sim/server.py`](../test1-arms-isaaclab/sim/server.py)) runs on a GPU machine. The HTTP handlers put
  each request on a queue and wait; the main loop takes them one at a time and only renders when the queue is empty
  ([`sim/server.py:259-292`](../test1-arms-isaaclab/sim/server.py#L259-L292 "class Job:"),
  [`sim/server.py:681-692`](../test1-arms-isaaclab/sim/server.py#L681-L692 'server = ThreadingHTTPServer(("0.0.0.0",')). Endpoints: `GET /info`, `/obs`, `/model`,
  `/truth`; `POST /act`, `/walk`, `/reset`, `/record` ([`sim/server.py:562-583`](../test1-arms-isaaclab/sim/server.py#L562-L583 "def handle(self, job: Job) -> dict:")).
  It listens on port 8765 on all interfaces with no authentication
  ([`sim/server.py:30`](../test1-arms-isaaclab/sim/server.py#L30 'parser.add_argument("--api_port", type=int,'),
  [`sim/server.py:681`](../test1-arms-isaaclab/sim/server.py#L681 'server = ThreadingHTTPServer(("0.0.0.0",')). The controller reaches it through an SSH tunnel to
  local port 18765 ([test 1 README](../test1-arms-isaaclab/README.md#run-it)).
- **Controller** ([`controller/run_episode.py`](../test1-arms-isaaclab/controller/run_episode.py) or
  [`controller/run_harness.py`](../test1-arms-isaaclab/controller/run_harness.py)) resets the plant, starts the
  recording, runs the model, and at the end runs the referee by calling `/truth` and `/act` directly.
- **Model.** Turn-based: the controller calls the model CLI once per turn and runs the code block from the reply
  itself. Continuous: the controller starts one agent session, and the agent calls the MCP tool
  ([`controller/robot_mcp.py`](../test1-arms-isaaclab/controller/robot_mcp.py), a small stdio JSON-RPC server), which
  calls `run_robot_code` in [`controller/harness_core.py`](../test1-arms-isaaclab/controller/harness_core.py). For
  Gemini on Vertex there is no MCP server; the controller's own loop calls `run_robot_code` for each function call
  ([`controller/run_harness.py:107-133`](../test1-arms-isaaclab/controller/run_harness.py#L107-L133 'elif backend == "vertex":')).
- **AI program.** Each program is written to `step-NN/code.py` and run as a separate Python process on the controller
  machine with `controller/` on its path, so it imports
  [`controller/robot_sdk.py`](../test1-arms-isaaclab/controller/robot_sdk.py) and
  [`controller/kin.py`](../test1-arms-isaaclab/controller/kin.py). The SDK turns calls into HTTP requests to the plant
  and appends every move and Jev call to the step's event log. There is no sandbox around this process; see
  [SECURITY.md](../SECURITY.md).
- **Jev.** The SDK calls the TypeSafe API from the program's own process, for the watchdog between move slices and for
  `jev.ask` ([`controller/robot_sdk.py:195-267`](../test1-arms-isaaclab/controller/robot_sdk.py#L195-L267 "class Jev:")).
- **Side tools.** [`controller/dashboard.py`](../test1-arms-isaaclab/controller/dashboard.py) serves a local page from
  the run folders, [`controller/replay.py`](../test1-arms-isaaclab/controller/replay.py) replays a run's programs on the
  plant, [`controller/bench.py`](../test1-arms-isaaclab/controller/bench.py) starts one turn-based run per model in
  parallel on separate plants, and [`controller/debrief.py`](../test1-arms-isaaclab/controller/debrief.py) and
  [`controller/ask_run.py`](../test1-arms-isaaclab/controller/ask_run.py) ask a model questions about a finished run.
- **Pod scripts.** [`pod/setup.sh`](../test1-arms-isaaclab/pod/setup.sh) installs pinned Isaac Lab;
  [`pod/run_server.sh`](../test1-arms-isaaclab/pod/run_server.sh) and
  [`pod/run_bed.sh`](../test1-arms-isaaclab/pod/run_bed.sh) start the cube and duvet plants;
  [`pod/wait_ready.sh`](../test1-arms-isaaclab/pod/wait_ready.sh) waits for `PLANT_READY`. `ref/` holds the NVIDIA
  scripts the plant was based on and is not used at run time.

One turn, continuous style:

1. The agent calls `run_robot_code(code, note)`.
2. `harness_core.py` records the step in `run.json`, writes `code.py` with the SDK preamble, and runs it.
3. The program calls `robot.observe()` and `robot.move_joints(...)`. Each watched move becomes several `/act` requests
   with a shared segment id, with a Jev call between them.
4. When the program exits, `harness_core.py` reads `/obs` and `/truth`, stores them in the step, and returns the
   program's output to the agent.

## Test 2: free-standing robot in MuJoCo

```mermaid
flowchart LR
  subgraph ctl["Controller machine"]
    RUN["controller/run.py"]
    AD["Agent session from an adapter"]
    MCP["robot_mcp.py and core.py"]
    JP["jev_proxy.py"]
  end
  subgraph pod["Robot machine"]
    EX["plant/exec_code.py as root"]
    PROG["AI program as user ai"]
    SDK["robot_sdk.py and harness h2.py"]
    SRV["plant/server.py with MuJoCo"]
  end
  RUN --> AD
  AD -->|tool call| MCP
  MCP -->|SSH, code on stdin| EX
  EX -->|setpriv| PROG
  PROG --> SDK
  SDK -->|robot socket| SRV
  EX -->|operator socket| SRV
  RUN -->|SSH and operator socket for the referee| SRV
  SDK -.->|jev.ask over reverse tunnel| JP
```

The diagram shows a pod. With `--pod local` both boxes are one computer: there is no SSH, `plant/localplant.py`
starts the plant, and the program runs as you instead of as `ai` (see [Local mode](#local-mode)).

The pieces:

- **Plant** ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py)) is one process per run on the robot
  machine, started by [`pod/start_robot.sh`](../test2-freestanding-mujoco/pod/start_robot.sh) with the run's noise seed.
  It loads the compiled scene `model/scene.mjb` and serves two Unix sockets with length-prefixed JSON messages
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L5-L9 "Two Unix sockets under /run/robot"),
  [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L39-L58 "def recv(conn):")):
  - `/run/robot/<name>.sock`, mode 0666: `info`, `obs`, `step`, `camera`, `reset`
    ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L414-L464 'if o == "info":'),
    [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L527 'serve(p, str(RUN / f"{a.name}.sock"), False, 0o666)')).
  - `/run/robot/<name>.op.sock`, mode 0600 (root): additionally `truth`, `scenario`, `budget`, `dump`, `shutdown`
    ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L465-L484 "if not op:"),
    [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L525 'threading.Thread(target=serve, args=(p, str(RUN / f"{a.name}.op.sock")')).
    `budget` carries the per-program rules of the run's setup: the robot-time budget and whether the walking policy
    may be switched on.
  A lock serialises requests from both sockets ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L413 "with self.lock:")).
  While locomotion is on, the plant runs the walking policy
  ([`plant/walk/walker.py`](../test2-freestanding-mujoco/plant/walk/walker.py)) every tick before stepping physics
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L157-L161 "if self.loco: # built-in locomotion owns the 12 leg motors")).
  On every tick it also updates the measurements for the strict verdict
  ([`plant/server.py`](../test2-freestanding-mujoco/plant/server.py#L223 "def strict_tick(self, ok):")).
- **Controller** ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py)) starts the plant, records the
  run's provenance, starts one agent session through an adapter, and after the session ends (normally or with an
  error) reads `truth`, dumps the trajectory and stops a local plant, all through
  [`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L107 "def start_robot(pod_id: str") and
  [`plant/opclient.py`](../test2-freestanding-mujoco/plant/opclient.py) on the operator socket. The verdicts come from
  [`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py#L52 "def referee_record(scenario: str").
- **Adapters** ([`controller/adapters/`](../test2-freestanding-mujoco/controller/adapters/)) start the agent session:
  Claude Code and Codex as CLIs with `robot_mcp.py` as their only tool server, and the OpenAI-compatible adapter as its
  own HTTP loop that calls the same tool function without an MCP server
  ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L200 "def call_tool(run_dir: Path, args)")).
  [adding-a-model.md](adding-a-model.md) describes them.
- **MCP tool** ([`controller/robot_mcp.py`](../test2-freestanding-mujoco/controller/robot_mcp.py) and
  [`controller/core.py`](../test2-freestanding-mujoco/controller/core.py)) records each call and sends the code over
  SSH on standard input to `plant/exec_code.py`. A dropped connection is retried every 10 s
  ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py#L84-L98 "def pod(pod_id: str, remote_cmd: str")); `exec_code.py`
  returns the stored result if the same step already ran, so a retry does not run the program twice
  ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L38-L45 "if not res_file.exists() and running.exists():")).
- **Executor** ([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py)) runs as root. Per program it
  looks up the setup's rules in [`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py), reads `truth`,
  sends the rules to the plant, runs the code as user `ai` with `setpriv`, reads `truth` again and returns one JSON
  object with output, images, times and the truth.
- **SDK and harnesses.** [`sdk/robot_sdk.py`](../test2-freestanding-mujoco/sdk/robot_sdk.py) speaks the robot socket.
  [`harness/h2.py`](../test2-freestanding-mujoco/harness/h2.py) and
  [`harness2/h2.py`](../test2-freestanding-mujoco/harness2/h2.py) are built on top of it and load
  `/srv/ai/share/robot_only.mjb` for their own kinematics. [`pod/install.sh`](../test2-freestanding-mujoco/pod/install.sh)
  copies them into `/srv/sdk` for the `ai` user.
- **Jev.** [`controller/jev_proxy.py`](../test2-freestanding-mujoco/controller/jev_proxy.py) runs on the controller
  and holds the TypeSafe key. The robot machine reaches it at `127.0.0.1:18770` through an SSH reverse tunnel
  ([`controller/jev_proxy.py`](../test2-freestanding-mujoco/controller/jev_proxy.py#L1-L4 "Local Jev proxy: the robot machine asks Jev"),
  [`harness/jev.py`](../test2-freestanding-mujoco/harness/jev.py#L13 '_URL = os.environ.get("JEV_PROXY", "http://127.0.0.1:18770")')).
  The command that opens the tunnel is not in the repo.
- **Model build.** [`plant/export_model.py`](../test2-freestanding-mujoco/plant/export_model.py) uses
  [`plant/h2_build.py`](../test2-freestanding-mujoco/plant/h2_build.py) and the files in `vendor/` to write
  `scene.mjb`, `robot_only.mjb`, `kinematics.json` and `standing_qpos.npy`. The `.mjb` files are not in the repo.
- **Operator tools.** [`plant/render_film.py`](../test2-freestanding-mujoco/plant/render_film.py) renders a dumped
  trajectory to video, and [`tools/verify_run.py`](../tools/verify_run.py) compares a run's recorded provenance with
  a checkout. The `pod/dev*.sh` scripts run the developer scripts in `tests/` against a private plant instance.

One tool call on a pod:

1. The agent calls `run_robot_code(code, note)` on the MCP server (or the OpenAI-compatible adapter calls
   `core.call_tool` itself).
2. `core.py` records the step and runs `ssh <pod> /srv/plantenv/bin/python plant/exec_code.py <name> <run id> <n> <setup>`
   with the code on standard input.
3. `exec_code.py` writes the program to `/srv/ai/<run id>/programs/`, reads `truth`, sends the setup's robot-time
   budget (180 s in bare, 300 s otherwise) and walking-policy rule to the plant, and runs the program as `ai`.
4. The program talks to the robot socket through the SDK or a harness. Robot time advances only on its `step` requests.
5. `exec_code.py` reads `truth` again and prints a JSON result; `core.py` stores the output, images and truth in the
   run folder and returns text, the call counter and images to the model.

### Local mode

[`plant/localplant.py`](../test2-freestanding-mujoco/plant/localplant.py) starts `plant/server.py` on this machine
with its sockets, logs and the programs' working folders under one scratch folder, and runs `plant/exec_code.py`
without `setpriv`: the program runs as you, with the repo's `sdk/` and harness folders on its path
([`plant/exec_code.py`](../test2-freestanding-mujoco/plant/exec_code.py#L63-L72 "if LOCAL:")).
[`controller/run_scripted.py`](../test2-freestanding-mujoco/controller/run_scripted.py) uses it to send hand-written
programs through the same `core.run_robot_code` path and referee, with no model; `run.py --pod local` uses it for a
model. CI runs the scripted stand and pick checks this way on Linux ([quickstart-local.md](quickstart-local.md#linux)).
