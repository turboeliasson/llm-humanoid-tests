#!/bin/bash
# Test harness v2 from the developer copy:  bash pod/dev2.sh tests/x.py [scenario]
cd /srv/work/llm-robot-bench
bash pod/install_dev.sh >/dev/null
bash pod/start_robot.sh devh ${2:-pick} >/dev/null
/srv/plantenv/bin/python plant/exec_code.py devh dev_$(date +%s) 1 harness2dev < $1 | /srv/plantenv/bin/python -c "
import json,sys
r=json.load(sys.stdin); print(r['output'][-5000:]); t=r['truth_after']
print('--- wall', r['exec_wall_s'], 'robot time', r['robot_time_after'], 'pelvis', t['pelvis'], 'up', t['pelvis_up'], 'fallen', t['fallen_now'], 'cube', t['cube'], 'lift', t['cube_bottom_above_table_m'], 'hold', t['stats'].get('max_lift_hold_s'), 'HAND ON FURNITURE s', t.get('hand_on_furniture_s'), [e for e in t['events'] if e['event']=='hand hit'])"
mkdir -p /srv/out/devh && /srv/plantenv/bin/python plant/opclient.py devh '{"op":"dump","path":"/srv/out/devh/traj.npz"}' >/dev/null
MUJOCO_GL=osmesa /srv/plantenv/bin/python plant/render_film.py /srv/out/devh/traj.npz /srv/out/devh/cut.mp4 hand overview | tail -1
