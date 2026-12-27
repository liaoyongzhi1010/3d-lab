#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"/..
dir=$PWD
do_warm(){ nice -n 19 python3 warm.py "$@"; }
if [ "$1" = add ];then
  cp contrast/warm.py supplement/
  cd supplement
  source setup.sh
  sha256sum -c add.sha256
  if [ "$(find runs -name K.json|wc -l)" != 9 ];then do_warm "$Z" generate.py repeat FK;fi
  do_warm "$P" score59.py screen repeat
  echo DONE_ADD
elif [ "$1" = fresh ];then
  cp contrast/warm.py ../inspect59x/
  cd ../inspect59x
  source setup.sh
  sha256sum -c protocol.sha256
  sha256sum -c run.sha256
  until grep -q '^DONE_ADD' "$dir"/supplement/add.log;do sleep 3;done
  if [ "$(find runs -name A.json 2>/dev/null|wc -l)" != 4 ];then do_warm "$Z" generate.py repeat A;fi
  CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" control.py repeat
  CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" prospect.py lock
  do_warm "$Z" prospect.py predict
  do_warm "$P" prospect.py evaluate
  echo FINAL5903
else exit 1;fi
