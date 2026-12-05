#!/bin/bash
# Stop every robot instance and stuck helper on the pod.
pkill -f "plant/[o]pclient.py"; pkill -f "plant/[s]erver.py"; sleep 0.5; rm -f /run/robot/*.sock; echo clean-ok
