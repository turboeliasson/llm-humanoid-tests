#!/usr/bin/env bash
# Wait until the plant prints PLANT_READY or dies; show the log tail.
LOG=/srv/h2sim-results/server.log
for i in $(seq 1 ${1:-170}); do
  grep -q PLANT_READY "$LOG" 2>/dev/null && break
  pgrep -f 'python /srv/work/h2-sharpa-sim/sim/server.py' >/dev/null || { echo DIED; break; }
  sleep 3
done
grep -v -E 'Module .* load|^\s*$' "$LOG" | tail -${2:-40}
