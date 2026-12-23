#!/usr/bin/env bash
# Submit from a shell on the host. From WSL use scripts/meiji_ia.py submit.
exec bash "$(dirname -- "$0")/launch.sh" submission.py "$@"
