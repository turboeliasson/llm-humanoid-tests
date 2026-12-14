#!/bin/bash
# (Re)start one robot instance:  bash pod/start_robot.sh NAME SCENARIO [SEED]   (SEED: sensor noise, default 0)
set -u
NAME=$1; SCEN=${2:-pick}; SEED=${3:-0}
cd /srv/work/llm-robot-bench
mkdir -p /run/robot /srv/logs
if [ -S /run/robot/$NAME.op.sock ]; then /srv/plantenv/bin/python plant/opclient.py $NAME '{"op":"shutdown"}' >/dev/null 2>&1 || true; sleep 0.5; fi
MUJOCO_GL=osmesa nohup /srv/plantenv/bin/python plant/server.py --name $NAME --scenario $SCEN --seed $SEED > /srv/logs/$NAME.log 2>&1 &
for i in $(seq 1 60); do grep -q ready /srv/logs/$NAME.log 2>/dev/null && break; sleep 0.5; done
tail -2 /srv/logs/$NAME.log
