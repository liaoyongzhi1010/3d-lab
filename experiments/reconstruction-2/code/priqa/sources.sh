#!/usr/bin/env bash
set -eu
source env.sh
mkdir -p "$R/code/priqa"
cd "$R/code/priqa"
checkout_pr_dependency(){
  local project="$1" folder="$2" ref="$3"
  shift 3
  if [[ ! -d "$folder/.git" ]]; then
    git init -q "$folder"
    git -C "$folder" remote add origin "https://github.com/$project.git"
  fi
  git -C "$folder" config remote.origin.promisor true
  git -C "$folder" config remote.origin.partialclonefilter blob:none
  git -C "$folder" fetch -q --depth 1 --filter=blob:none origin "$ref"
  git -C "$folder" restore --source=FETCH_HEAD --worktree -- "$@"
  git -C "$folder" rev-parse FETCH_HEAD > "$folder/.revision"
  echo "$folder $ref"
}
case "$1" in
  priqa) checkout_pr_dependency Kakaomacao/PR-IQA PR-IQA 0bf6622a3a92d16643f88df8b9f14be7287ddda6 pr_iqa inference.py LICENSE ;;
  loftup) checkout_pr_dependency andrehuang/loftup loftup 718fcdc18741718802b9a0b3a57734886382eaf3 featurizers upsamplers hubconf.py LICENSE ;;
  vggt) checkout_pr_dependency facebookresearch/vggt vggt 44b3afbd1869d8bde4894dd8ea1e293112dd5eba vggt ;;
  dino) checkout_pr_dependency facebookresearch/dinov2 dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8 dinov2 hubconf.py LICENSE ;;
esac
