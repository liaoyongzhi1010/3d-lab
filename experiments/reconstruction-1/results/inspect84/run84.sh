#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
bash go84.sh SI TR >gen84.log 2>&1
GEO84_STAGE=mask bash rungeo84.sh $(cat queue.txt) >mask84.log 2>&1 &
maskjob=$!
bash scores84.sh $(cat queue.txt) >score84.log 2>&1
wait "$maskjob"
bash rungeo84.sh $(cat queue.txt) >geo84.log 2>&1
echo COMPLETE
