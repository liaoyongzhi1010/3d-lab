#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p weights vendor/inf vendor/geo
get(){
    id="$1"; f="$2"; hash="$3"
    if ! test -s "weights/$f"; then
        curl -C - -fsSL --connect-timeout 20 --speed-time 90 --speed-limit 1024 --retry 5 "https://huggingface.co/$id/$f" -o "weights/$f.part"
        echo "$hash  weights/$f.part" | sha256sum -c -
        mv "weights/$f.part" "weights/$f"
    else echo "$hash  weights/$f" | sha256sum -c -;fi
}
case "$1" in
    geo) get LinShan/GeoLRM/resolve/9a52827600f2c7e4ae36bac47e6c7edfcae9d8d3 geolrm.ckpt c6b8f03318513f76ad95babd7127511c36bb7dde93b29da254158d1cbc6d7343;;
    splat) get ritianyu/SplatAnything/resolve/cea57139b63da978424b5faca31e06573261215e SplatAnything.ckpt acbb2544cc213a78ecad3ad1f4b88f4a751831a056433331738c30d7b13b3c5c;;
    world) get ritianyu/SplatAnything/resolve/cea57139b63da978424b5faca31e06573261215e worldmirror2.safetensors 0e37dcf97576b1d8d9ef16faf3f6fb57bfd1d02e287255d5540117e229077795;;
    geosrc) curl -fLsS --retry 3 https://codeload.github.com/alibaba-yuanjing-aigclab/GeoLRM/tar.gz/da3f30fb6a52f1833f55bf422726e66670ce935f -o vendor/geo.tgz
        tar -xzf vendor/geo.tgz --strip-components=1 -C vendor/geo;;
    inf) curl -fLsS --retry 3 https://codeload.github.com/zju3dv/InfiniSplat/tar.gz/8e8c2f33b7b2e01a77d47e73a8900bb9c86a9488 -o vendor/inf.tgz
        tar -xzf vendor/inf.tgz --strip-components=1 -C vendor/inf --wildcards '*/InfiniSplat_v3/*';;
esac
