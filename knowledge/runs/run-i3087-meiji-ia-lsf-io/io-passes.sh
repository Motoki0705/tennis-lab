#!/usr/bin/env bash
set -euo pipefail
probe=$1
date -u '+utc=%FT%TZ'
for condition in 'nfs small' 'tmp small' 'nfs large' 'tmp large' 'tmp small' 'nfs small' 'tmp large' 'nfs large'; do
    read -r location shape <<<"$condition"
    bash "$probe/io-run.sh" "$probe" read "$location" "$shape" "$location"
done
