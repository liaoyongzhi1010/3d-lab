#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
python3 -B unique83.py
if [[ -s recon83.txt ]]; then
   GEO83_STAGE=mask bash rungeo83.sh $(cat recon83.txt) >mask83.log 2>&1 &
   maskpid=$!
fi
if [[ -s queue83.txt ]]; then
   bash scores83.sh $(cat queue83.txt) >metric83.log 2>&1
fi
if [[ -s recon83.txt ]]; then
   wait "$maskpid"
   bash rungeo83.sh $(cat recon83.txt) >geo83.log 2>&1
fi
echo "COMPLETE"
