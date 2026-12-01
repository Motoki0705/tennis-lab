#!/usr/bin/env bash
set -euo pipefail
umask 077
probe=$1
action=$2
location=$3
shape=$4
label=$5
export LC_ALL=C
scratch=$(<"$probe/local-path")
case "$location" in
    nfs) root="$probe/io" ;;
    tmp) root="$scratch/io" ;;
    *) exit 2 ;;
esac
python3 "$probe/io-probe.py" "$action" "$root" "$shape" "$label"
