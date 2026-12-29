#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
python3 -B baseline83.py
echo "Prepared $(wc -w < abaseline83.txt) inputs"
for n in {1..1200}; do
  if [[ $(find geo -path '*-S/record.json'|wc -l) -eq $(wc -w < recon83.txt) ]]; then
    bash rungeo83.sh $(cat abaseline83.txt) >ageo83.log 2>&1
    tail -3 ageo83.log
    exit 0
  fi
  sleep 3
done
exit 76
