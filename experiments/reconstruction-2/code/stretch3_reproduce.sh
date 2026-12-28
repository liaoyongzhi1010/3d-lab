#!/usr/bin/env bash
# Run in the isolated chapter 4 directory, after detail20 and hq25.
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
cpu(){ CUDA_VISIBLE_DEVICES="" python -u "$@"; }
gpu(){ flock tmp/gpu.lock python -u "$@"; }
gpu "$P/stretch3_prepare.py"
gpu "$P/stretch3_fit.py" Uniform Zone Balance CalEqual
gpu "$P/stretch3_grow.py" Grow Safe Tail
gpu "$P/stretch3_guard.py" Patch Guard Self
groups=(Uniform Zone Balance CalEqual Grow Safe Tail Patch Guard Self)
cpu "$P/stretch3_score.py" final "${groups[@]}"
cpu "$P/stretch3_transfer.py" final "${groups[@]}"
cpu "$P/stretch3_fig.py" first Balance
cpu "$P/stretch3_fig.py" second Grow
cpu "$P/stretch3_fig.py" safe Safe
cpu "$P/stretch3_fig.py" final Patch
cpu "$P/stretch3_pack.py" final final
cpu "$P/stretch3_fig.py" guard Guard
gpu "$P/stretch3_reveal.py" Reveal
groups+=(Reveal)
cpu "$P/stretch3_score.py" reveal "${groups[@]}"
cpu "$P/stretch3_transfer.py" reveal "${groups[@]}"
cpu "$P/stretch3_fig.py" reveal Reveal
cpu "$P/stretch3_pack.py" reveal reveal

