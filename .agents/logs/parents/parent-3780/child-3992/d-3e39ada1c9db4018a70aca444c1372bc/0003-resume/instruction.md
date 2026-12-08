## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T091559Z_6b988a36275c_i3992-stage-and-verify",
      "name": "i3992-stage-and-verify",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2977.563,
      "log": "[local path]",
      "log_excerpt": "Published clip_058 (59/69)\nPublished clip_059 (60/69)\nPublished clip_060 (61/69)\nPublished clip_061 (62/69)\nPublished clip_062 (63/69)\nPublished clip_063 (64/69)\nPublished clip_064 (65/69)\nPublished clip_065 (66/69)\nPublished clip_066 (67/69)\nPublished clip_067 (68/69)\nPublished clip_068 (69/69)\n0b1f136127a6615d3ebe948e2d\"}, \"candidate_verify\": {\"clips\": 69, \"files\": 39089, \"manifest_sha256\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\", \"match_id\": \"match_001\"}, \"seconds\": 2969.031, \"source_verify\": {\"clips\": 69, \"files\": 36605, \"manifest_sha256\": \"da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d\", \"match_id\": \"match_001\"}, \"standard_clip_reads\": 69}"
    },
    {
      "job_id": "20261208T092320Z_ceb7132a54c3_i3992-baseline-web-retry",
      "name": "i3992-baseline-web-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 247.008,
      "log": "[local path]",
      "log_excerpt": "{\n  \"statistics_version\": \"analytics_statistics.v19\",\n  \"clips\": 69,\n  \"cells\": 3412\n}\n40 tables saved."
    }
  ]
}
