#!/usr/bin/env bash
# Start (or restart) the lockstep plant in the background on the pod.
export PATH=$HOME/.local/bin:$PATH
mkdir -p /srv/h2sim-results
for p in $(pgrep -f '^/srv/IsaacLab/.venv/bin/python /srv/work/h2-sharpa-sim/sim/server.py'); do kill "$p"; done
cd /srv/IsaacLab
nohup xvfb-run -a -s "-screen 0 1280x720x24" uv run --extra video --extra viser python /srv/work/h2-sharpa-sim/sim/server.py --device cuda:0 --viz viser,newton_gl "$@" \
  > /srv/h2sim-results/server.log 2>&1 &
echo "started pid $!"
