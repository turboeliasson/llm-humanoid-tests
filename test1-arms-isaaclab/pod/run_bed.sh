#!/usr/bin/env bash
# Start the bed scene as a separate plant (API :8775, offscreen GL camera only) without touching the main plant.
export PATH=$HOME/.local/bin:$PATH
mkdir -p /srv/h2sim-results/bed
for p in $(pgrep -f 'sim/server.py .*--scene bed'); do kill "$p"; done
cd /srv/IsaacLab
nohup xvfb-run -a -s "-screen 0 1280x720x24" uv run --extra video --extra viser python /srv/work/h2-sharpa-sim/sim/server.py \
  --scene bed --api_port 8775 --log_dir /srv/h2sim-results/bed --device cuda:0 --viz newton_gl "$@" \
  > /srv/h2sim-results/bed/server.log 2>&1 &
echo "started pid $!"
for i in $(seq 1 200); do
  grep -q -E "PLANT_READY|Traceback" /srv/h2sim-results/bed/server.log 2>/dev/null && break
  sleep 3
done
grep -v -E "^\||Module .* load|^\s*$" /srv/h2sim-results/bed/server.log | tail -30
