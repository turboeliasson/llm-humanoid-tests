#!/bin/bash
# Render the last part of a run at real speed:  bash pod/cut.sh RUN FROM_SECONDS
cd /srv/work/llm-robot-bench
/srv/plantenv/bin/python - <<PY
import numpy as np
z=np.load('/srv/out/$1/traj.npz'); t=z['t']; q=z['qpos']
a=int(np.searchsorted(t, float($2)))
np.savez_compressed('/srv/out/$1/final.npz', t=t[a:], qpos=q[a:]); print('frames', len(t)-a)
PY
MUJOCO_GL=osmesa /srv/plantenv/bin/python plant/render_film.py /srv/out/$1/final.npz /srv/out/$1/final.mp4 overview hand
