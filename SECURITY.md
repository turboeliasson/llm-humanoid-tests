# Security

The real security risk in this project is that it runs Python code written by a language model, with no human
reading it first. The model is told to control a robot, and its code usually does just that, but nothing about the
model guarantees it. This page says what the code does to contain those programs, what it does not do, and how to
report a problem.

Everything below is read from the code. File and line links point at the place to check.

## Test 2 (`test2-freestanding-mujoco/`)

The model's programs run on a separate robot machine (a rented Linux box in the published runs), not on the machine
that runs the model.

What the setup does:

- **Separate user.** [`pod/setup.sh:15`](test2-freestanding-mujoco/pod/setup.sh#L15) creates an unprivileged user
  `ai`. [`plant/exec_code.py:57-58`](test2-freestanding-mujoco/plant/exec_code.py#L57-L58) runs every program as that
  user with `setpriv --reuid ai --regid ai --init-groups`.
- **Small environment.** The program gets only the robot socket path, its attachment folder, `PYTHONPATH`, `HOME`,
  `PATH`, two Python settings, the Jev proxy address and the setup name
  ([`plant/exec_code.py:52-54`](test2-freestanding-mujoco/plant/exec_code.py#L52-L54)). No API keys are passed.
- **Separate Python environments.** Bare programs use an environment with numpy, SciPy, Pillow and OpenCV; harness
  programs use one that also has MuJoCo ([`pod/setup.sh:11-14`](test2-freestanding-mujoco/pod/setup.sh#L11-L14),
  [`plant/exec_code.py:51`](test2-freestanding-mujoco/plant/exec_code.py#L51)).
- **Locked project folder.** [`pod/install.sh:16-17`](test2-freestanding-mujoco/pod/install.sh#L16-L17) sets the
  project folder (simulator, scene model, operator tools, run records) to mode 700. Only copies of the SDK, the
  harnesses and the robot description are made readable
  ([`pod/install.sh:5-13`](test2-freestanding-mujoco/pod/install.sh#L5-L13)).
  [`pod/smoke.sh:18-25`](test2-freestanding-mujoco/pod/smoke.sh#L18-L25) checks that a bare program can neither read
  the simulator source nor import MuJoCo.
- **Two sockets.** Ground truth, scenario changes, the time budget, trajectory dumps and shutdown are only on the
  operator socket, mode 0600 and owned by root
  ([`plant/server.py:353-371`](test2-freestanding-mujoco/plant/server.py#L353-L371),
  [`plant/server.py:412`](test2-freestanding-mujoco/plant/server.py#L412)).
- **Limits.** 900 s of wall time and 300 s of robot time per program
  ([`plant/exec_code.py:22`](test2-freestanding-mujoco/plant/exec_code.py#L22),
  [`plant/exec_code.py:49`](test2-freestanding-mujoco/plant/exec_code.py#L49),
  [`plant/exec_code.py:56-64`](test2-freestanding-mujoco/plant/exec_code.py#L56-L64)), at most four images back to
  the model ([`plant/exec_code.py:67`](test2-freestanding-mujoco/plant/exec_code.py#L67)), 60 calls per run.
- **The Jev key stays home.** The TypeSafe key stays on the controller machine. The robot machine reaches a small
  proxy through an SSH reverse tunnel ([`controller/jev_proxy.py:1-4`](test2-freestanding-mujoco/controller/jev_proxy.py#L1-L4)).
- **The model's own agent is narrow.** Claude Code runs with no built-in tools, only the robot tool allowed, no
  settings files, in an empty temporary folder, and with `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` removed from
  its environment ([`controller/adapters/claude_code.py:26-33`](test2-freestanding-mujoco/controller/adapters/claude_code.py#L26-L33)).

What it does not do:

- **No container, VM or system-call filter.** There are no memory, CPU or process limits beyond the wall-clock timeout
  and `OMP_NUM_THREADS=2`.
- **No network isolation.** A program can open network connections, including to the unauthenticated Jev proxy on
  `127.0.0.1:18770`, which spends the operator's TypeSafe quota.
- **Leftover processes.** On a timeout, `subprocess.run` kills only the program's own process. Anything it started in
  the background can keep running, and could keep sending `step` requests to the robot while the model is thinking.
  The time budget is only reset when the next program starts
  ([`plant/exec_code.py:49`](test2-freestanding-mujoco/plant/exec_code.py#L49)).
- **Runs on the same machine can see each other.** Every run uses the same `ai` user. Each run's working folder
  `/srv/ai/<run id>` is owned by `ai` ([`plant/exec_code.py:47`](test2-freestanding-mujoco/plant/exec_code.py#L47)),
  so a program can read and change other runs' folders, and every robot socket is mode 0666
  ([`plant/server.py:414`](test2-freestanding-mujoco/plant/server.py#L414)), so it could command another run's robot.
  The published runs shared one machine and several ran at the same time.
- **Results folder permissions.** `exec_code.py` writes each step's result, including ground truth, under
  `/srv/results/<run id>/` without setting restrictive permissions
  ([`plant/exec_code.py:26-28`](test2-freestanding-mujoco/plant/exec_code.py#L26-L28),
  [`plant/exec_code.py:71`](test2-freestanding-mujoco/plant/exec_code.py#L71)). With the usual umask of 022 those
  files are readable by `ai`. Camera images under `/run/robot/<name>/` are world-readable on purpose
  ([`plant/server.py:103`](test2-freestanding-mujoco/plant/server.py#L103),
  [`plant/server.py:267-268`](test2-freestanding-mujoco/plant/server.py#L267-L268)).
- **A private simulator is possible in the harness setups.** `robot_only.mjb` (the robot on a floor, with full
  dynamics) is readable, and MuJoCo is installed for harness programs, so a program could simulate the robot itself.
  That is a benchmark integrity issue more than a security one; see [docs/methodology.md](docs/methodology.md).
- **`setpriv` without `--no-new-privs`.** Set-uid programs on the machine stay usable by `ai`.
- **SSH host keys are not checked.** The controller connects as root with `StrictHostKeyChecking=no` and
  `UserKnownHostsFile=/dev/null` ([`controller/core.py:35`](test2-freestanding-mujoco/controller/core.py#L35)).

## Test 1 (`test1-arms-isaaclab/`)

Test 1 has no containment. Each program runs as an ordinary Python process on the controller machine, as the
operator's own user, with a copy of the operator's environment variables and the controller's Python environment
([`controller/run_episode.py:215-220`](test1-arms-isaaclab/controller/run_episode.py#L215-L220),
[`controller/harness_core.py:73-76`](test1-arms-isaaclab/controller/harness_core.py#L73-L76)). It can read and write
the operator's files and reach the network.

- The SDK reads the TypeSafe key from `TYPESAFE_API_KEY` or the macOS keychain inside the program's own process
  ([`controller/robot_sdk.py:201-209`](test1-arms-isaaclab/controller/robot_sdk.py#L201-L209)), so the program can read
  that key too, and anything it prints ends up in the published log.
- The plant's HTTP API has no authentication, listens on all interfaces
  ([`sim/server.py:681`](test1-arms-isaaclab/sim/server.py#L681)), and includes ground truth, reset and recording.
  The prompt tells the model not to call it directly. Nothing enforces that.
- The model-side restrictions are real but cover only the model's own agent: `claude -p --tools ""`, `codex exec -s
  read-only`, `agy --sandbox --mode plan`, each in an empty folder
  ([`controller/run_episode.py:98-135`](test1-arms-isaaclab/controller/run_episode.py#L98-L135)). The code they produce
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
