#!/usr/bin/env bash
# Fetch the pinned #4891 sources, the official V-JEPA code and the ViT-L checkpoint. Safe to repeat.
# usage: prepare.sh <any tennis-lab checkout holding the #4891 commit>
set -euo pipefail
repo=$(cd "$1" && pwd)
out=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source_commit=47e42258354aca6c0559de8258aa56f9caafeae7
official_commit=204698b45b3712590f06245fbfba32d3be539812
url=https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
weights=$out/weights/vjepa2_1_vitl_dist_vitG_384.pt

if [[ ! -d $out/mono-scene-fm-src ]]; then
    pending=$(mktemp -d "$out/.source-XXXXXX")
    git -C "$repo" archive "$source_commit" src | tar -x -C "$pending"
    mv -T "$pending" "$out/mono-scene-fm-src"
fi
if [[ ! -d $out/vjepa2-official ]]; then
    pending=$(mktemp -d "$out/.official-XXXXXX")
    git init -q "$pending"
    git -C "$pending" fetch -q --depth 1 https://github.com/facebookresearch/vjepa2 "$official_commit"
    git -C "$pending" checkout -q --detach FETCH_HEAD
    mv -T "$pending" "$out/vjepa2-official"
fi
if [[ ! -f $weights ]]; then
    mkdir -p "${weights%/*}"
    curl -fsS -C - --retry 10 --retry-all-errors --speed-limit 10000 --speed-time 60 -o "$weights.partial" "$url"
    mv "$weights.partial" "$weights"
fi
# The digests are checked whenever the files are used (conditions.py).
sha256sum "$weights"
