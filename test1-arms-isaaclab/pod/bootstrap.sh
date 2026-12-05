#!/usr/bin/env bash
# Fresh pod: install the stack (setup.sh) and the viewer extras, then start the plant.
set -e
bash pod/setup.sh
export PATH=$HOME/.local/bin:$PATH
cd /srv/IsaacLab && uv sync --extra video --extra viser 2>&1 | tail -1
cd /srv/work/h2-sharpa-sim && bash pod/run_server.sh && sleep 10 && bash pod/wait_ready.sh 300 3
