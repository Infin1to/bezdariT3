#!/bin/bash
set -euo pipefail
case "${1:-}" in
  ping)
    exec python3 /opt/go1/app/ping.py
    ;;
  T3)
    set +u
    source /opt/ros/humble/setup.bash
    source /opt/go1_interfaces/install/setup.bash
    set -u
    exec python3 /opt/go1/app/run_t3.py
    ;;
  *)
    exit 64
    ;;
esac
