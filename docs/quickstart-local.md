# Run test 2 on your own computer

This runs the test 2 robot (the free-standing H2 Plus in MuJoCo) on one ordinary computer: CPU only, no cloud
machine, no SSH and no model. A hand-written robot program from `test2-freestanding-mujoco/tests/` goes through
the same path a model's program takes, and the referee gives its verdict. Use it to check that your install works
before you change anything.

Tested on macOS on Apple silicon (M5, 24 GB) with Python 3.12. On Linux, CI runs steps 1 to 3 on Ubuntu 24.04
(x86-64, no GPU) on every push and pull request. Linux needs one extra package for the camera; see "Linux" below.

From a fresh clone to the first verdict took about 3 minutes here: 2 min 17 s to install with pip (mostly
downloads), 15 s to build the model and 27 s for the stand check.

Read the last section before you let a model drive the local robot. Local mode is not a sandbox.

## What you need

- git, and [uv](https://docs.astral.sh/uv/) or Python 3.11 or newer with pip
- about 600 MB of disk: about 330 MB of Python packages and two compiled model files of about 100 MB each
- no GPU
- on Linux, for the pick programs only: `libegl1` (see "Linux" below)

## 1. Install

```
git clone https://github.com/turboeliasson/llm-humanoid-tests.git
cd llm-humanoid-tests
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ".[ai]"
```

Without uv: `python3.12 -m venv .venv` and then `.venv/bin/pip install ".[ai]"`.

This installs MuJoCo 4.0.1 (the version the published runs used), NumPy and onnxruntime (for the trained walking
policy). The `ai` extra adds what the robot programs may import: OpenCV (the pick programs find the cube with it),
Pillow and SciPy. Nothing from the repo is packaged; everything runs from the checkout.

## 2. Build the robot model

```
.venv/bin/python test2-freestanding-mujoco/plant/export_model.py --mjb-only
```

This compiles the robot and the scene from the files in `test2-freestanding-mujoco/vendor/` into
`test2-freestanding-mujoco/model/scene.mjb` and `robot_only.mjb`. They are not in git. It took 12 to 15 seconds
here. The first lines of the output should be:

```
kinematics.json matches the committed file
standing_qpos.npy matches the committed file
nq 89 nv 87 nu 75 mass 74.58
```

If a line says `DIFFERS`, your MuJoCo is not 4.0.1 or something in `vendor/` changed. The robot still runs, but its
physics may not match the published runs.

## 3. Run a scripted episode

Stand check, with harness 1. It took 27 and 50 seconds in two runs here:

```
.venv/bin/python test2-freestanding-mujoco/controller/run_scripted.py --cond harness --scenario stand \
    test2-freestanding-mujoco/tests/stand.py
```

It prints the plant's start line, the program's own output, the referee's JSON and then one summary line:

```
referee: PASS (stand, harness) robot time 11.0 s, wall 49.8 s, falls 0, upright True, max lift hold 0.0 s
```

Pick check, with harness 1. It took 106 and 156 seconds in two runs here:

```
.venv/bin/python test2-freestanding-mujoco/controller/run_scripted.py --cond harness --scenario pick \
    test2-freestanding-mujoco/tests/pick.py
```

```
referee: PASS (pick, harness) robot time 31.16 s, wall 155.9 s, falls 0, upright True, max lift hold 4.64 s
```

The wall time depends on your CPU and on what else it is doing: the plant ran 1.6 to 5 times slower than real
time on this laptop. The verdict, the robot time and the end positions in `run.json` were identical in both runs.
Exit code 0 means the referee passed the episode, 1 that it failed it, 2 that a program did not run at all.

What a pass means here: the plant, the harness and the referee work together on your machine. It is not a solved
task. The stand referee only checks that the robot never fell and is upright at the end; it does not check the
hand-above-head part of the stand task, and `tests/stand.py` does not try it
([open question 16](open-questions.md#16-stand-referee-check-the-hand-above-the-head)). The pick referee checks that
the cube was held at least 10 cm above the table for 2 seconds while the robot stood without leaning on the table. In
the pick run above the right hand's fingers also touched the table top for 0.74 s; `run.json` records that as
`hand_on_furniture_s`, but the referee does not count it.

The summary line and the exit code give the original verdict. `run.json` also has the strict verdict for pick, walk
and carry under `referee.strict` ([strict-referee.md](strict-referee.md)). For the pick run above it passes too: the
cube was held in the right hand, touching nothing else, for 4.64 s, and the table contact is only measured, because
the Harness 1 prompt does not ask for it.

Each program in `tests/` was written for one setup. Pass the matching `--cond`:

| Programs | `--cond` | Run locally so far |
|---|---|---|
| `stand.py`, `pick.py`, `step.py`, `turn.py`, `walk*.py`, `*_dbg.py` | `harness` | `stand.py` (stand), `pick.py` (pick): pass, on the Mac and in Linux CI |
| `pick2.py`, `carry2.py`, `carry3.py`, `carry4.py`, `strict_walk_stop.py`, `strict_walk_no_stop.py` | `harness2` | `pick2.py` (pick): pass; `carry2.py` (carry): pass, strict verdict fail; the two walks: see [strict-referee.md](strict-referee.md#checked-with-real-episodes) |
| `loco.py` to `loco4.py` | `harness2` | not yet |

The `loco*.py` programs import only the bare SDK, but they switch on the trained walking policy, and since #20 the
plant allows that only in the Harness 2 setup. Run with `--cond bare`, their first step is refused.

Leave out `jev.py`: it only asks Jev a question, and Jev is a hosted model (see below). You can pass several
programs in one go; each one becomes one step, like one tool call of a model.

## Where things go

- The run folder: `test2-freestanding-mujoco/runs-local/<run id>/`, in the same format as `runs/`: `run.json`
  (steps, timings, referee) and per program `step-NNN/code.py`, `output.txt` and any images the program attached,
  plus `traj.npz`, the robot's recorded motion. `plant/render_film.py` can turn that into a video (install the
  `film` extra first). Use `--out DIR` to put run folders somewhere else.
- Scratch files: `<system temp folder>/llm-humanoid-<your user id>/` (set `ROBOT_LOCAL_DIR` to change it). The plant
  log and MuJoCo's own warnings are in `logs/`, the sockets in `run/`, and each run's working folder (where the
  programs run and keep files between steps) in `ai/<run id>/`.
- The plant is shut down at the end, also on Ctrl-C. To check: `.venv/bin/python
  test2-freestanding-mujoco/plant/localplant.py status`, and `... localplant.py stop scripted` to stop one.
- Every scripted run names its plant `scripted`, and starting a plant stops a running one with the same name. Run one
  scripted episode at a time, or give each its own `ROBOT_LOCAL_DIR`
  ([open question 14](open-questions.md#14-give-each-local-plant-its-own-name)).

Jev, the judgment model harness 2 can call, is a hosted model. The scripted runner points the harness at an address
where nothing listens, so Jev is never called and harness 2 carries on without it, as it does on the pod when Jev is
down.

## Linux

CI runs this page on Linux on every push and pull request: the `local-runner` job in
[.github/workflows/ci.yml](../.github/workflows/ci.yml), on GitHub's Ubuntu 24.04 machines (x86-64, 4 CPUs, no GPU).
It installs with `python -m venv .venv` and `.venv/bin/pip install ".[ai]"`, builds the model and fails unless both
committed files match, runs the stand check twice and the pick check once, and fails unless the referee passes every
run. It runs the stand check a third time in a `python:3.12-slim` container, which has no `ps` and no OpenGL
libraries, and fails unless all three stand runs recorded exactly the same trajectory. Each workflow run keeps the
run folders and the plant log for 30 days as the artifact `local-runner-linux`, and its summary page lists the
verdict and end positions of every run. The job takes about 2 minutes.

The one extra thing Linux needs is OpenGL for the head camera, which the pick programs use. The local plant sets
`MUJOCO_GL=egl` unless you set it yourself. Without a GPU, Mesa's software renderer does the job:

```
sudo apt-get install libegl1 libgl1-mesa-dri
```

On the CI machines `libgl1-mesa-dri` was already installed and `libegl1` was not. Without `libegl1` the stand check
still runs, and the pick check fails at its first camera picture with "PyOpenGL found no EGL library to bind to".
OSMesa (`apt-get install libosmesa6` and `MUJOCO_GL=osmesa`, which the cloud setup used) also rendered a test picture
on these machines, but CI does not run the pick check with it.

### Same verdicts, different last digits

This is what the Mac and the CI machines gave, read from `run.json` and `traj.npz` of two runs on the Mac and of the
run folders CI uploaded:

| | macOS, Apple M5 | Linux CI, x86-64 |
|---|---|---|
| model build | both files match | both files match |
| stand: verdict, robot time, falls | PASS, 11.0 s, 0 | PASS, 11.0 s, 0 |
| stand: pelvis at the end (m) | -1.0018, -0.0084, 1.0086 | the same |
| pick: verdict, robot time, longest lift hold | PASS, 31.16 s, 4.64 s | PASS, 31.16 s, 4.64 s |
| pick: highest lift, time a hand touched the table | 0.1156 m, 0.74 s | the same |
| pick: cube at the end (m) | 0.4015, -0.1704, 1.1399 | the same |
| pick: pelvis at the end (m) | -0.0184, -0.0023, 1.0084 | -0.0183, -0.0023, 1.0084 on CPUs with AVX-512; -0.0184, -0.0022, 1.0084 on an AMD EPYC 7763, which has no AVX-512 |
| wall time, stand and pick | 6 s and 19 s, with the laptop otherwise idle | 4 to 10 s and 12 to 21 s |

So the results are not bit for bit the same. The trajectories in `traj.npz` differ from the first 20 ms tick on. In
the stand check the largest difference over the whole run is below 1e-7 (in the orientation of the cube, which just
sits on the table), and the 4 decimals `run.json` keeps hide it. In the pick check the grasp makes it grow: against a
CI run on an AVX-512 machine, one finger joint differs by up to 0.03 rad for a moment and the pelvis by up to 0.05
mm, which is enough to change the fourth decimal of the pelvis end position.

Two things contribute. MuJoCo itself: a 10 s rollout of `model/scene.mjb` with fixed motor targets, one arm move and
one push, and no harness code in the loop, gave different bits on the Mac and on Linux (the pelvis ended 0.0004 mm
apart) and the same bits on the three CPU models I ran it on in CI (Intel Xeon 6975P-C, AMD EPYC 7763 and AMD EPYC
9V74). And NumPy: `np.linalg.solve` and matrix products, which the harness uses for its kinematics, give different
last bits on CPUs with and without AVX-512, so the harness sends slightly different motor commands. That is why CI
machines with and without AVX-512 end the pick with different pelvis positions. On any one machine the runs repeat
exactly, and CI checks that for the stand check. The Mac had NumPy 2.5.4 and CI had NumPy 2.5.5.

## The risk: local mode is not a sandbox

Everything here runs as you. That is fine for the programs in `tests/`, which are short and which you can read first.
It is not fine for programs a model writes. If you point a model at the local robot (the pod name `local` in
`test2-freestanding-mujoco/controller/core.py`), every program it writes runs on your computer as your user. It can
read your files, SSH keys and saved credentials, use your network, and delete things. The model is told it controls
a robot; nothing in local mode stops a program from doing something else, and a buggy one can do damage by accident.

On the cloud machine the setup is different (`pod/setup.sh`, `pod/install.sh`, `plant/exec_code.py`):

- every program runs as a separate unprivileged user `ai` (`setpriv --reuid ai --regid ai`) in its own folder
- that user can read only copies of what it is meant to have: the SDK for its setup in `/srv/sdk`, and
  `kinematics.json` and `robot_only.mjb` in `/srv/ai/share`. The project folder with the simulator, the scene model,
  the operator tools and the run records is readable by root only (`chmod 700`)
- it gets the robot's own socket only. The operator socket (ground truth, scenario reset, shutdown) is root only
- each setup has its own Python environment, and the bare one has no MuJoCo
- each program gets at most 180 s of robot time in bare and 300 s in the harness setups, and 900 s of wall time, with
  a minimal environment (the published runs had 300 s of robot time in every setup)
- the machine is rented and thrown away afterwards, and the Jev API key never goes to it (`controller/jev_proxy.py`)

Nothing in those scripts blocks the network, so even the cloud setup is a fence that keeps the model away from the
simulator and the referee, not a hardened sandbox.

None of this happens in local mode. On top of the safety problem, a local program can also read the scene model,
talk to the operator socket and, in the bare setup, import MuJoCo. It could rehearse moves in a copy of the
simulator or read the ground truth, which the test is meant to rule out. Results of model runs in local mode are not
comparable with the published runs.

If you want a model to drive the local robot anyway, run the whole thing, model client included, inside a throwaway
virtual machine or container that has none of your files, keys or credentials, log the model client in there with
a token you can revoke, and delete the machine afterwards. A separate user account on your own computer is better
than nothing, but it still has your network and every file that is readable by all users.
