#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env78.sh
exec 9>../inspect72/pilot.lock
flock 9
exec nice -n 19 python3 ../inspect77/launch.py "$P" -B fields78.py "$@"
