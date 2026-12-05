#!/usr/bin/env bash
for p in $(pgrep -f '^/srv/IsaacLab/.venv/bin/python examples/'); do kill "$p"; done
pkill -x Xvfb || true
cd /srv/IsaacLab
grep -E "Cfg" source/isaaclab_newton/isaaclab_newton/physics/__init__.pyi | head -30
echo ---SHAPES
grep -n -E "^class |^    [a-z_]+: " source/isaaclab/isaaclab/sim/spawners/shapes/shapes_cfg.py | head -30
echo ---SPAWNER
grep -n -E "^class |^    [a-z_]+: " source/isaaclab/isaaclab/sim/spawners/spawner_cfg.py | head -40
echo ---SCHEMAS
grep -n -E "^class " source/isaaclab/isaaclab/sim/schemas/*.py | head -30
echo ---SIMCTX
grep -n -E "    def (render|step|reset|forward|is_running|get_physics_dt)" source/isaaclab/isaaclab/sim/simulation_context.py
