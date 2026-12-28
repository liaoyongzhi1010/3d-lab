#!/bin/bash
set -e
for tick in $(seq 1 1080);do
  if grep -q FINISHED61 ../inspect61/queue2.log;then
    bash experiment.sh X214 H17 H07 H02 X212 X162 G09 X106 X082 N24 R00 X210
    exit
  fi
  sleep 10
done
exit 75
