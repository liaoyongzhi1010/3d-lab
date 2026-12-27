#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
until [ "$(find data -name depth.json|wc -l)" -eq 13 ]; do sleep 3;done
nice -n 18 python3 idle.py "$Z" generate.py screen F
