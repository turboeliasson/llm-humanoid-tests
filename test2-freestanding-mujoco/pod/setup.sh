#!/bin/bash
# One-time setup of the robot machine. Run from the synced project root on the pod.
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq libosmesa6 libosmesa6-dev libgl1 libglfw3 libegl1 ffmpeg util-linux >/dev/null
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1)
export PATH="$HOME/.local/bin:$PATH"
[ -d /srv/plantenv ] || uv venv -q --python 3.12 /srv/plantenv
uv pip install -q --python /srv/plantenv/bin/python "mujoco==4.0.1" "numpy==2.5.4" pillow imageio imageio-ffmpeg PyOpenGL onnxruntime
[ -d /srv/aienv ] || uv venv -q --python 3.12 /srv/aienv
uv pip install -q --python /srv/aienv/bin/python "numpy==2.5.4" scipy pillow opencv-python-headless
[ -d /srv/aienv_h ] || uv venv -q --python 3.12 /srv/aienv_h
uv pip install -q --python /srv/aienv_h/bin/python "numpy==2.5.4" scipy pillow opencv-python-headless "mujoco==4.0.1"
id ai >/dev/null 2>&1 || useradd -m -s /bin/bash ai
bash pod/install.sh
echo setup-ok
