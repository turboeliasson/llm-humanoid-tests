#!/usr/bin/env bash
cd /srv/IsaacLab
sed -n 80,182p source/isaaclab/isaaclab/sim/spawners/spawner_cfg.py
echo ---SIMCFG; grep -n -E "^class |^    [a-z_]+: " source/isaaclab/isaaclab/sim/simulation_cfg.py | head -40
echo ---TABLECOLLIDER; grep -n -A14 "def _table_collider" examples/tablecloth.py
echo ---RETRIEVE; grep -n -A6 "def retrieve_file_path" source/isaaclab/isaaclab/utils/assets.py
echo ---ARTDATA; grep -n -E "    def (joint_names|body_names|find_joints|find_bodies|set_joint_position_target)" source/isaaclab/isaaclab/assets/articulation/base_articulation.py | head
grep -n -E "def (body_link_pos_w|body_pos_w|joint_pos|root_pos_w|body_link_pose_w)\b" -r source/isaaclab/isaaclab/assets/articulation/ source/isaaclab_newton/isaaclab_newton/assets/ 2>/dev/null | head
