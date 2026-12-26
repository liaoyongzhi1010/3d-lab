#!/usr/bin/env bash
set -eu
source env.sh
mkdir -p models/priqa code/priqa cache/priqa tmp/priqa logs/priqa
fetch_pr_weight() {
  local f="$R/models/priqa/$1" url="$2" hash="$3"
  if ! test -s "$f"; then
    curl -fsSL --retry 3 --connect-timeout 15 --max-time 2200 -C - "$url" -o "$f.part"
    if [[ "$hash" != "-" ]]; then echo "$hash  $f.part" | sha256sum -c -; fi
    mv "$f.part" "$f"
  fi
  sha256sum "$f"
}
case "$1" in
  priqa)
    fetch_pr_weight priqa.safetensors https://huggingface.co/kakaomacao/PR-IQA/resolve/80ffda10c5b1073a7957834977cf7cffe348cdea/model.safetensors 4f3e3f0115a2a7417145abca560ac5ea6529c7760bf43c508e15f2bc18ffd109
    ;;
  vggt)
    fetch_pr_weight vggt.safetensors https://huggingface.co/facebook/VGGT-1B/resolve/860abec7937da0a4c03c41d3c269c366e82abdf9/model.safetensors f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e
    ;;
  dino)
    fetch_pr_weight dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -
    fetch_pr_weight loftup.bin https://huggingface.co/haiwen/loftup-dinov2s/resolve/main/pytorch_model.bin -
    ;;
esac
