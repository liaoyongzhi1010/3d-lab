#!/usr/bin/env bash
# Use previously frozen point-conditioned and Gaussian-conditioned videos.
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
cpu(){ CUDA_VISIBLE_DEVICES="" python -u "$@"; }
gpu(){ flock tmp/gpu.lock python -u "$@"; }
gpu "$P/stretch3_prepare.py"
gpu "$P/focus4_probe.py"
gpu "$P/focus4_fit.py" Quiet One Solid
gpu "$P/focus4_area.py" Clear Mild Calm
gpu "$P/focus4_aa.py" W Uniform F4Mild Patch
gpu "$P/focus4_ray.py" EdgeRay Edge AtRest
gpu "$P/focus4_color.py" Color Light Base
gpu "$P/focus4_depth.py"
gpu "$P/focus4_add.py" Extend OnlyFit NoCut Boundary
gpu "$P/focus4_pdepth.py"
gpu "$P/focus4_pcd.py" Front Lift NoAdd Broad
gpu "$P/focus4_join.py" SoftJoin Join Overlap Keep
gpu "$P/focus4_multi.py" Track Seed Build Mixed
cpu "$P/focus4_review.py" Uniform Patch F4Uniform512 F4Front F4NoAdd F4Lift F4Broad F4SoftJoin F4Join F4Overlap F4Keep F4Track F4Seed F4Build F4Mixed
cpu "$P/focus4_view.py" F4Front F4Lift F4Broad F4Join F4SoftJoin F4Overlap F4Seed F4Build F4Mixed
cpu "$P/focus4_side.py" F4NoCut
cpu "$P/stretch3_score.py" f4original F4Lower F4Wider F4Soft F4Quiet F4One F4Solid F4Clear F4Mild F4Calm F4AAW F4AAUniform F4AAF4Mild F4AAPatch F4EdgeRay F4Edge F4AtRest F4Color F4Light F4Base F4Extend F4OnlyFit F4NoCut F4Boundary
gpu "$P/focus4_shade.py" Shade Core Complete
cpu "$P/focus4_view.py" F4Shade F4Complete
cpu "$P/stretch3_score.py" f4shade F4Shade F4Core F4Complete

