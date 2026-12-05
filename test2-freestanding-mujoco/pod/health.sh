#!/bin/bash
pkill -f "plant/[r]ender_film.py"; sleep 1
free -g | sed -n 2p; pgrep -fa "plant/[s]erver.py" | cut -c1-90; ls /run/robot/*.sock | wc -l
