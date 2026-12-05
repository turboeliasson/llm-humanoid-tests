#!/bin/bash
# Developer test through the raw interface:  bash pod/devbare.sh tests/x.py [scenario]
cd /srv/work/llm-robot-bench
export PATH="$HOME/.local/bin:$PATH"
/srv/plantenv/bin/python -c "import onnxruntime" 2>/dev/null || uv pip install -q --python /srv/plantenv/bin/python onnxruntime
bash pod/install.sh >/dev/null
bash pod/start_robot.sh devh ${2:-walk} >/dev/null; tail -3 /srv/logs/devh.log
/srv/plantenv/bin/python plant/exec_code.py devh dev_$(date +%s) 1 bare < $1 | /srv/plantenv/bin/python -c "
import json,sys
r=json.load(sys.stdin); print(r['output'][-5000:]); t=r['truth_after']
print('--- wall', r['exec_wall_s'], 'robot time', r['robot_time_after'], 'pelvis', t['pelvis'], 'up', t['pelvis_up'], 'fallen', t['fallen_now'], 'stats', t['stats'])"
