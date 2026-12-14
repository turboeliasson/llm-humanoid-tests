# Run test 2 on your own computer

This runs the test 2 robot (the free-standing H2 Plus in MuJoCo) on one ordinary computer: CPU only, no cloud
machine, no SSH and no model. A hand-written robot program from `test2-freestanding-mujoco/tests/` goes through
the same path a model's program takes, and the referee gives its verdict. Use it to check that your install works
before you change anything.

Tested on macOS on Apple silicon (M5, 24 GB) with Python 3.12. Linux should work the same way, but nobody has
tried it yet (see "Linux" below).

From a fresh clone to the first verdict took about 3 minutes here: 2 min 17 s to install with pip (mostly
downloads), 15 s to build the model and 27 s for the stand check.

Read the last section before you let a model drive the local robot. Local mode is not a sandbox.

## What you need

- git, and [uv](https://docs.astral.sh/uv/) or Python 3.11 or newer with pip
- about 600 MB of disk: about 330 MB of Python packages and two compiled model files of about 100 MB each
- no GPU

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
hand-above-head part of the stand task, and `tests/stand.py` does not try it. The pick referee checks that the cube
was held at least 10 cm above the table for 2 seconds while the robot stood without leaning on the table. In the
pick run above the right hand's fingers also touched the table top for 0.74 s; `run.json` records that as
`hand_on_furniture_s`, but the referee does not count it.

Each program in `tests/` was written for one setup. Pass the matching `--cond`:

| Programs | `--cond` | Run locally so far |
|---|---|---|
| `stand.py`, `pick.py`, `step.py`, `turn.py`, `walk*.py`, `*_dbg.py` | `harness` | `stand.py` (stand), `pick.py` (pick): pass |
| `pick2.py`, `carry2.py`, `carry3.py`, `carry4.py` | `harness2` | `pick2.py` (pick): pass |
| `loco.py` to `loco4.py` | `bare` | not yet |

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

Jev, the judgment model harness 2 can call, is a hosted model. The scripted runner points the harness at an address
where nothing listens, so Jev is never called and harness 2 carries on without it, as it does on the pod when Jev is
down.

## Linux

Not tried yet. The plant needs an offscreen OpenGL context only for the head camera (the stand check does not use
it). On Linux the local plant sets `MUJOCO_GL=egl` unless you set it yourself. If EGL is not available, install
OSMesa (`apt-get install libosmesa6`, which is what the cloud setup used) and run with `MUJOCO_GL=osmesa`.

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
- each program gets at most 300 s of robot time and 900 s of wall time, with a minimal environment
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
