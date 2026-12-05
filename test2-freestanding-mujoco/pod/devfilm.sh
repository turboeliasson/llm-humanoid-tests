#!/bin/bash
# Dump the dev robot's recorded motion and render the last N seconds with a hand close-up.
cd /srv/work/llm-robot-bench
mkdir -p /srv/out/devh
/srv/plantenv/bin/python plant/opclient.py devh '{"op":"dump","path":"/srv/out/devh/traj.npz"}'
/srv/plantenv/bin/python - <<PY
import numpy as np
z=np.load('/srv/out/devh/traj.npz'); t=z['t']; q=z['qpos']
a=int(${1:-1000}); b=int(${2:-1700})
np.savez_compressed('/srv/out/devh/cut.npz', t=t[a:b], qpos=q[a:b]); print('frames', len(t), 'cut', a, b, 'times', float(t[a]), float(t[min(b,len(t))-1]))
PY
MUJOCO_GL=osmesa /srv/plantenv/bin/python plant/render_film.py /srv/out/devh/cut.npz /srv/out/devh/cut.mp4 hand overview
