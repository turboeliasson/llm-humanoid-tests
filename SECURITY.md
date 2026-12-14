# Security

The real security risk in this project is that it runs Python code written by a language model, with no human
reading it first. The model is told to control a robot, and its code usually does just that, but nothing about the
model guarantees it. This page says what the code does to contain those programs, what it does not do, and how to
report a problem.

Everything below is read from the code. File and line links point at the place to check.

## Test 2 (`test2-freestanding-mujoco/`)

On a pod, the model's programs run on a separate robot machine (a rented Linux box in the published runs), not on the
machine that runs the model. Local mode (`--pod local`) is the exception, see [below](#local-mode-is-not-a-sandbox).

What the pod setup does:

- **Separate user.** [`pod/setup.sh`](test2-freestanding-mujoco/pod/setup.sh#L15 "id ai >/dev/null 2>&1 || useradd -m -s /bin/bash ai")
  creates an unprivileged user `ai`, and [`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L77 'cmd = ["setpriv", "--reuid", "ai", "--regid", "ai", "--init-groups",')
  runs every program as that user with `setpriv --reuid ai --regid ai --init-groups`.
- **Small environment.** The program gets only the robot socket path, its attachment folder, `PYTHONPATH`, `HOME`,
  `PATH`, two Python settings, the Jev proxy address and the setup name
  ([`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L60-L62 'env = {"ROBOT_SOCK": os.path.join(RUN_DIR'),
  [`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L74-L76 'pypath = "/srv/sdk/bare" if cond == "bare"')).
  No API keys are passed.
- **Separate Python environments.** Bare programs use an environment with numpy, SciPy, Pillow and OpenCV; harness
  programs use one that also has MuJoCo ([`pod/setup.sh`](test2-freestanding-mujoco/pod/setup.sh#L11-L14 "[ -d /srv/aienv ] || uv venv")).
- **Locked project folder.** [`pod/install.sh`](test2-freestanding-mujoco/pod/install.sh#L16-L17 "# the simulator, the scene model, operator tools")
  sets the project folder (simulator, scene model, operator tools, run records) to mode 700. Only copies of the SDK,
  the harnesses and the robot description are made readable
  ([`pod/install.sh`](test2-freestanding-mujoco/pod/install.sh#L5-L13 "mkdir -p /srv/sdk/bare /srv/sdk/harness")).
  [`pod/smoke.sh`](test2-freestanding-mujoco/pod/smoke.sh#L19-L25 "LEAK: can read plant") checks that a bare program can neither read
  the simulator source nor import MuJoCo.
- **Two sockets.** Ground truth, scenario changes, the per-program rules, trajectory dumps and shutdown are only on the
  operator socket, mode 0600 and owned by root
  ([`plant/server.py`](test2-freestanding-mujoco/plant/server.py#L465-L484 "if not op:"),
  [`plant/server.py`](test2-freestanding-mujoco/plant/server.py#L525 'threading.Thread(target=serve, args=(p, str(RUN / f"{a.name}.op.sock"), True, 0o600)')).
- **Limits.** 900 s of wall time per program, and 180 s of robot time in bare or 300 s in the harness setups
  ([`plant/setups.py`](test2-freestanding-mujoco/plant/setups.py#L16-L17 "ROBOT_TIME_S = {"),
  [`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L80 "p = subprocess.run(cmd, capture_output=True, text=True, timeout=WALL")),
  at most four images back to the model ([`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L89 'for f in sorted(attach.glob("*.png"))[:4]:')),
  60 calls per run. The published runs had 300 s of robot time in every setup
  ([0.1.0: `plant/exec_code.py:22`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/plant/exec_code.py#L22 "BUDGET, WALL = 300.0, 900")).
- **The walking policy only where it belongs.** Before every program `exec_code.py` tells the plant, over the operator
  socket, whether the program's setup may switch on the trained walking policy, and the plant refuses the request
  otherwise ([`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L59 'op(name, {"op": "budget", "seconds": rule["robot_time_s"]'),
  [`plant/server.py`](test2-freestanding-mujoco/plant/server.py#L423-L424 "if refused := step_refusal(r, self.walking_policy):")).
  This keeps the setups honest more than it protects anything. The published runs had no such check
  ([0.1.0: `plant/server.py:320-329`](https://github.com/turboeliasson/llm-humanoid-tests/blob/7cc977fd9be76baee1b19f0509f65f00bf07067d/test2-freestanding-mujoco/plant/server.py#L320-L329 'if "loco" in r:')).
- **The Jev key stays home.** The TypeSafe key stays on the controller machine. The robot machine reaches a small
  proxy through an SSH reverse tunnel ([`controller/jev_proxy.py`](test2-freestanding-mujoco/controller/jev_proxy.py#L1-L4 "Local Jev proxy: the robot machine asks Jev")).
- **The model's own agent is narrow.** Claude Code runs with no built-in tools, only the robot tool allowed, no
  settings files, in an empty temporary folder, and with `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` removed from
  its environment ([`controller/adapters/claude_code.py`](test2-freestanding-mujoco/controller/adapters/claude_code.py#L23-L38 "def run(s: Session) -> None:")).
  Codex runs with its shell, web search, sub-agents and the user's own config turned off, in a read-only sandbox, with
  only `HOME`, `PATH`, `USER`, `LANG`, `TMPDIR` and `CODEX_HOME` in its environment
  ([`controller/adapters/codex.py`](test2-freestanding-mujoco/controller/adapters/codex.py#L45 'ENV_KEEP = ("HOME", "PATH", "USER", "LANG", "TMPDIR", "CODEX_HOME")')).
  The OpenAI-compatible adapter has no agent of its own: it runs the tool loop itself and never writes its API key to
  the run folder ([adding-a-model.md](docs/adding-a-model.md#before-you-run-it-the-risks)).

What it does not do:

- **No container, VM or system-call filter.** There are no memory, CPU or process limits beyond the wall-clock timeout
  and `OMP_NUM_THREADS=2`.
- **No network isolation.** A program can open network connections, including to the unauthenticated Jev proxy on
  `127.0.0.1:18770`, which spends the operator's TypeSafe quota.
- **Leftover processes.** On a timeout, `subprocess.run` kills only the program's own process. Anything it started in
  the background can keep running, and could keep sending `step` requests to the robot while the model is thinking.
  The time budget and the walking-policy rule are only set again when the next program starts
  ([`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L59 'op(name, {"op": "budget", "seconds": rule["robot_time_s"]')).
- **Runs on the same machine can see each other.** Every run uses the same `ai` user. Each run's working folder
  `/srv/ai/<run id>` is owned by `ai` ([`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L57 'subprocess.run(["chown", "-R", "ai:ai", str(work)], check=False)')),
  so a program can read and change other runs' folders, and every robot socket is mode 0666
  ([`plant/server.py`](test2-freestanding-mujoco/plant/server.py#L527 'serve(p, str(RUN / f"{a.name}.sock"), False, 0o666)')), so it could
  command another run's robot. The published runs shared one machine per round and several ran at the same time.
- **Results folder permissions.** `exec_code.py` writes each step's result, including ground truth, under
  `/srv/results/<run id>/` without setting restrictive permissions
  ([`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L35-L37 'res_dir = (Path(LOCAL) / "results" if LOCAL'),
  [`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L93 "res_file.write_text(result)")). With the usual umask of 022
  those files are readable by `ai`. Camera images under `/run/robot/<name>/` are world-readable on purpose
  ([`plant/server.py`](test2-freestanding-mujoco/plant/server.py#L104 "os.chmod(self.img_dir, 0o755)"),
  [`plant/server.py`](test2-freestanding-mujoco/plant/server.py#L376-L377 'for p in (str(base) + "_rgb.npy"')).
- **A private simulator is possible in the harness setups.** `robot_only.mjb` (the robot on a floor, with full
  dynamics) is readable, and MuJoCo is installed for harness programs, so a program could simulate the robot itself.
  That is a benchmark integrity issue more than a security one; see [docs/methodology.md](docs/methodology.md).
- **`setpriv` without `--no-new-privs`.** Set-uid programs on the machine stay usable by `ai`.
- **SSH host keys are not checked.** The controller connects as root with `StrictHostKeyChecking=no` and
  `UserKnownHostsFile=/dev/null` ([`controller/core.py`](test2-freestanding-mujoco/controller/core.py#L61 '"StrictHostKeyChecking=no"')).

### Local mode is not a sandbox

With `--pod local` (and in `controller/run_scripted.py`, which always uses it) the plant and the programs run on your
own computer, as you ([`plant/localplant.py`](test2-freestanding-mujoco/plant/localplant.py#L12 "This is not a sandbox."),
[`plant/exec_code.py`](test2-freestanding-mujoco/plant/exec_code.py#L10-L11 "The program runs as YOU, not as a")). None of the pod
measures above apply: a program can read your files, keys and saved credentials, use your network, reach the operator
socket and import MuJoCo in every setup. That is fine for the hand-written programs in `tests/` that you have read. For
a model, run everything, model client included, in a throwaway virtual machine or container with none of your files
or credentials. [docs/quickstart-local.md](docs/quickstart-local.md#the-risk-local-mode-is-not-a-sandbox) explains it in
full.

## Test 1 (`test1-arms-isaaclab/`)

Test 1 has no containment. Each program runs as an ordinary Python process on the controller machine, as the
operator's own user, with a copy of the operator's environment variables and the controller's Python environment
([`controller/run_episode.py:215-220`](test1-arms-isaaclab/controller/run_episode.py#L215-L220 "t0 = time.time()"),
[`controller/harness_core.py:73-76`](test1-arms-isaaclab/controller/harness_core.py#L73-L76 "env = dict(os.environ, PYTHONPATH=str(ROOT /")). It can read and write
the operator's files and reach the network.

- The SDK reads the TypeSafe key from `TYPESAFE_API_KEY` or the macOS keychain inside the program's own process
  ([`controller/robot_sdk.py:201-209`](test1-arms-isaaclab/controller/robot_sdk.py#L201-L209 "def _c(self):")), so the program can read
  that key too, and anything it prints ends up in the published log.
- The plant's HTTP API has no authentication, listens on all interfaces
  ([`sim/server.py:681`](test1-arms-isaaclab/sim/server.py#L681 'server = ThreadingHTTPServer(("0.0.0.0",')), and includes ground truth, reset and recording.
  The prompt tells the model not to call it directly. Nothing enforces that.
- The model-side restrictions are real but cover only the model's own agent: `claude -p --tools ""`, `codex exec -s
  read-only`, `agy --sandbox --mode plan`, each in an empty folder
  ([`controller/run_episode.py:98-135`](test1-arms-isaaclab/controller/run_episode.py#L98-L135 'if backend == "claude":')). The code they produce
  runs without those limits.

If you run test 1, do it on a machine and user account that hold nothing you care about, with no secrets in the
environment except the ones the run needs, and keep the plant's port behind the SSH tunnel.

## What the published logs contain

The run logs are meant to be published as the code wrote them. The known exceptions (hand annotations in some
`run.json` files, and files the code writes that were left out) are listed in
[docs/methodology.md](docs/methodology.md#threats-to-validity) and [docs/run-format.md](docs/run-format.md#files-the-code-writes-that-are-not-published).
If you find a key, token, password or private detail
in any file in this repository, report it privately as described below rather than in a public issue.

## Reporting a problem

- Use GitHub private vulnerability reporting: on the repository page, open **Security**, then **Report a
  vulnerability**. This keeps the report private between you and the maintainer.
- If that option is not shown, open a normal issue that says which area is affected (for example "test 2 sandbox" or
  "secret in a run log") without a working exploit or the secret itself, and ask for a private way to send the
  details.

Useful things to include: which test and setup, the file and line, what a program can do that it should not, and how
you checked it. Reports about the benchmark's fairness rather than security (for example a way to pass the referee
without doing the task) are welcome as normal issues; see [CONTRIBUTING.md](CONTRIBUTING.md).

This is a small research project run by one person. There is no bug bounty and no guaranteed response time.
