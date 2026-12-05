#!/usr/bin/env bash
# One-time pod setup: uv, Isaac Lab (kit-less, Newton only) pinned, headless GL bits.
set -euo pipefail
ISAACLAB_REF="${ISAACLAB_REF:-542e0077614fe1e5cdbe45eece3fe036cf42da16}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git git-lfs xvfb libgl1 libegl1 libglu1-mesa ffmpeg >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -d /srv/IsaacLab/.git ]; then
  git clone --filter=blob:none https://github.com/isaac-sim/IsaacLab.git /srv/IsaacLab
fi
cd /srv/IsaacLab && git fetch -q origin "$ISAACLAB_REF" && git checkout -q "$ISAACLAB_REF"
uv sync --extra video 2>&1 | tail -5
uv run python -c "import isaaclab, newton, warp as wp; wp.init(); print('isaaclab', isaaclab.__version__ if hasattr(isaaclab,'__version__') else '?', 'newton', newton.__version__, 'warp', wp.__version__)"
echo SETUP_OK
