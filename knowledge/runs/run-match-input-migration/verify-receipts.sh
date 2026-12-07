#!/usr/bin/env bash
set -euo pipefail
bundle=knowledge/runs/run-match-input-migration
baseline=${1:?Specify the private Web baseline output directory}
baseline=$(realpath "$baseline")
cmp "$bundle/old-before.json" "$bundle/old-after.json"
diff -u <(cut -d ' ' -f1 "$bundle/media-before.txt") <(cut -d ' ' -f1 "$bundle/media-after.txt")
jq -e '.camera_offsets == 4 and .rally_intervals == 69 and .confirmed_scores == 69
  and .match_settings_equal and .mismatches == 0 and .same_inode == 282
  and .raw_video_sha256_equal == 4 and .audio_sha256_equal == 2
  and .clip_video_sha256_equal == 276 and .old_file_inventory_equal == 353' "$bundle/parity.json"
jq -e '.dry_run and (.layout_errors | length == 0) and .unit[0].local' "$bundle/storage-scan.json"
cmp "$bundle/web-table-counts.txt" "$baseline/table-counts.tsv"
cmp "$bundle/web-baseline-sha256.txt" "$baseline/SHA256SUMS"
(cd "$baseline" && sha256sum --check --status SHA256SUMS)
test "$(cat "$baseline/build.exit")" = 0
jq -e '.clip_count == 69 and (.metric_snapshots | length == 3412)' "$baseline/statistics.json"
