#!/bin/bash
# Copy what the AI's programs may read into /srv/sdk and /srv/ai/share, and lock the rest away from user "ai".
# Run after every sync, from the project root on the pod.
set -eu
mkdir -p /srv/sdk/bare /srv/sdk/harness /srv/sdk/harness2 /srv/ai/share /run/robot
cp sdk/robot_sdk.py /srv/sdk/bare/
rm -rf /srv/sdk/harness/*
cp -r harness/. /srv/sdk/harness/ 2>/dev/null || true
rm -rf /srv/sdk/harness2/*
cp -r harness2/. /srv/sdk/harness2/ 2>/dev/null || true
cp model/kinematics.json /srv/ai/share/
[ -f model/robot_only.mjb ] && cp model/robot_only.mjb /srv/ai/share/ || true
chmod -R a+rX /srv/sdk /srv/ai/share
chown ai:ai /srv/ai
chmod 755 /srv/ai /run/robot
# the simulator, the scene model, operator tools and run records are not readable by the AI's user
chmod 700 "$(pwd)"
echo install-ok
