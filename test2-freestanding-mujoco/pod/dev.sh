#!/bin/bash
# Developer test of the harness against a private robot instance:  bash pod/dev.sh tests/x.py [scenario] [keep]
cd /srv/work/llm-robot-bench
bash pod/install.sh >/dev/null
[ "${3:-}" = keep ] || bash pod/start_robot.sh devh ${2:-pick} >/dev/null
RID=dev_$(date +%s)
/srv/plantenv/bin/python plant/exec_code.py devh $RID 1 ${4:-harness} < $1 | /srv/plantenv/bin/python -c "
import json,sys,base64,os
r=json.load(sys.stdin); print(r['output'][-6000:]); t=r['truth_after']
print('--- wall', r['exec_wall_s'], 'robot time', r['robot_time_after'], 'pelvis', t['pelvis'], 'up', t['pelvis_up'], 'fallen', t['fallen_now'], 'leaning', t['leaning'], 'cube', t['cube'], 'lift', t['cube_bottom_above_table_m'], 'hold', t['stats'].get('max_lift_hold_s'))
os.makedirs('/srv/logs/dev', exist_ok=True)
for i in r['images']: open('/srv/logs/dev/'+i['name'],'wb').write(base64.b64decode(i['png_b64']))"
