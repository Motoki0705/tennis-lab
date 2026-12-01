#!/usr/bin/env bash
set -euo pipefail
umask 077
probe=$1
action=$2
scratch=$(<"$probe/local-path")
source_dir="$scratch/drive-src"
download_dir="$scratch/drive-dst"
config="$HOME/.config/tennis-lab/rclone-drive.conf"
parent=gdrive:tennis_lab/operations/meiji-ia
name=_probe-3087
remote="$parent/$name"
export LC_ALL=C

rcl() {
    "$scratch/rclone" --config "$config" --stats 0 --transfers 4 --checkers 4 \
        --retries 1 --low-level-retries 3 --contimeout 8s --timeout 30s "$@"
}

probe_id() {
    local listing
    listing=$(rcl lsjson "$parent") || return 2
    printf '%s\n' "$listing" | python3 -c '
import json, sys
matches = [item for item in json.load(sys.stdin) if item["Name"] == sys.argv[1]]
if not matches:
    sys.exit(3)
if len(matches) != 1 or not matches[0]["IsDir"] or not matches[0].get("ID"):
    sys.exit(2)
print(matches[0]["ID"])
' "$name"
}

assert_owned() {
    local observed
    observed=$(probe_id)
    [[ $observed == "$(<"$scratch/drive-root-id")" ]]
}

timed() {
    local label=$1 count=$2 bytes=$3 start elapsed
    shift 3
    start=$(date +%s%N)
    rcl "$@"
    elapsed=$(( $(date +%s%N) - start ))
    awk -v label="$label" -v count="$count" -v bytes="$bytes" -v ns="$elapsed" \
        'BEGIN { printf "%s files=%d bytes=%d seconds=%.3f MB/s=%.2f\n", label, count, bytes, ns/1e9, bytes*1e3/ns }'
}

case "$action" in
    prepare)
        [[ -r $config ]]
        if probe_id >/dev/null; then
            printf '%s\n' 'Drive probe path already exists' >&2
            exit 1
        elif [[ $? -ne 3 ]]; then
            printf '%s\n' 'Drive probe path could not be verified' >&2
            exit 1
        fi
        mkdir -m 700 -p "$source_dir/small" "$download_dir/small"
        dd if="$scratch/io/large.bin" of="$source_dir/large.bin" bs=8M count=16 iflag=fullblock status=none
        [[ $(stat -c %s "$source_dir/large.bin") == 134217728 ]]
        for ((i=0; i<128; i++)); do
            printf -v file '%05d.bin' "$i"
            cp -- "$scratch/io/small/$file" "$source_dir/small/$file"
        done
        rcl mkdir "$remote"
        probe_id >"$scratch/drive-root-id"
        printf '%s\n' 'Drive probe created after checking absence'
        ;;
    up-large)
        assert_owned
        timed drive-up-large 1 134217728 copyto "$source_dir/large.bin" "$remote/large.bin"
        ;;
    up-small)
        assert_owned
        timed drive-up-small 128 13107200 copy "$source_dir/small" "$remote/small"
        ;;
    down-large)
        assert_owned
        timed drive-down-large 1 134217728 copyto "$remote/large.bin" "$download_dir/large.bin"
        ;;
    down-small)
        assert_owned
        timed drive-down-small 128 13107200 copy "$remote/small" "$download_dir/small"
        ;;
    verify)
        assert_owned
        for side in "$source_dir" "$download_dir"; do
            (cd "$side" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >"$side.sha256"
        done
        cmp "$source_dir.sha256" "$download_dir.sha256"
        [[ $(wc -l < "$source_dir.sha256") == 129 ]]
        rcl size --json "$remote" | python3 -c '
import json, sys
data = json.load(sys.stdin)
assert data["count"] == 129 and data["bytes"] == 147324928, data
print("Drive count={} bytes={} roundtrip_SHA256=match".format(data["count"], data["bytes"]))
'
        ;;
    cleanup)
        assert_owned
        rcl lsjson -R "$remote" | python3 -c '
import json, sys
items = json.load(sys.stdin)
expected = {"large.bin": (False, 134217728), "small": (True, -1)}
expected.update({"small/{:05}.bin".format(i): (False, 102400) for i in range(128)})
seen = set()
for item in items:
    name = item["Path"]
    shape = item["IsDir"], -1 if item["IsDir"] else item["Size"]
    if name in seen or expected.get(name) != shape:
        sys.exit("Unexpected item in Drive probe directory")
    seen.add(name)
'
        rcl purge "$remote" --drive-use-trash=false
        if probe_id >/dev/null; then
            printf '%s\n' 'Drive probe still exists' >&2
            exit 1
        elif [[ $? -ne 3 ]]; then
            printf '%s\n' 'Drive probe deletion could not be verified' >&2
            exit 1
        fi
        printf '%s\n' 'Drive probe absent after permanent deletion'
        ;;
    *) exit 2 ;;
esac
