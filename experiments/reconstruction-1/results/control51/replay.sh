#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env51.sh
if [ "$#" -gt 0 ]; then cases="$*"; fi
for arm in ${ARMS:-ZD U}; do
    nice -n 12 python3 idle.py "$Z" generate.py "$arm" $cases
    nice -n 12 python3 idle.py "$P" evaluate.py "${arm#Z}" $cases
done
