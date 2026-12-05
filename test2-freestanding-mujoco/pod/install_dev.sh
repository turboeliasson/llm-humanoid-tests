#!/bin/bash
# Developer copy of harness v2 (does not touch the copy that live runs use).
mkdir -p /srv/sdk/harness2dev && rm -rf /srv/sdk/harness2dev/* && cp -r harness2/. /srv/sdk/harness2dev/ && chmod -R a+rX /srv/sdk/harness2dev && echo devinstall-ok
