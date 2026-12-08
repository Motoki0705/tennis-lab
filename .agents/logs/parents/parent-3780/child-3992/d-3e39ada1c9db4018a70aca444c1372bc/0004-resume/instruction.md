## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T100745Z_308364412567_i3992-baseline-web-all-tables",
      "name": "i3992-baseline-web-all-tables",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 264.071,
      "log": "[local path]",
      "log_excerpt": "{\n  \"statistics_version\": \"analytics_statistics.v19\",\n  \"clips\": 69,\n  \"cells\": 3412\n}\n40 tables saved."
    },
    {
      "job_id": "20261208T100745Z_a98ca1103a6a_i3992-candidate-web-all-tables",
      "name": "i3992-candidate-web-all-tables",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 264.064,
      "log": "[local path]",
      "log_excerpt": "{\n  \"statistics_version\": \"analytics_statistics.v19\",\n  \"clips\": 69,\n  \"cells\": 3412\n}\n40 tables saved."
    },
    {
      "job_id": "20261208T100745Z_9a1ed4774006_i3992-preparation-equivalence",
      "name": "i3992-preparation-equivalence",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 194.578,
      "log": "[local path]",
      "log_excerpt": "Prepared match_001/clip_059 (475 frames)\nPrepared match_001/clip_060 (313 frames)\nPrepared match_001/clip_061 (487 frames)\nPrepared match_001/clip_062 (430 frames)\nPrepared match_001/clip_063 (341 frames)\nPrepared match_001/clip_064 (1252 frames)\nPrepared match_001/clip_065 (355 frames)\nPrepared match_001/clip_066 (613 frames)\nPrepared match_001/clip_067 (543 frames)\nPrepared match_001/clip_068 (462 frames)\n0c724b29cb2f4155c80beffb6b7af6816ea26204f064132cd5185a0c9982b5f6  [local path]": \"61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c\", \"compared_archives\": 69, \"manifest_sha256\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\", \"match_checksums_sha256\": \"34e3c98de7daa80ad43bc94545d22100199464ee2f8c51e45a4bfdec911e0c5c\", \"prepared_inputs_sha256\": \"0c724b29cb2f4155c80beffb6b7af6816ea26204f064132cd5185a0c9982b5f6\", \"seconds\": 187.382}"
    },
    {
      "job_id": "20261208T100745Z_f56c05c3937b_i3992-apply-dry-run",
      "name": "i3992-apply-dry-run",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 160.888,
      "log": "[local path]",
      "log_excerpt": "    \"replace\": {\n      \"inventory\": 2,\n      \".json\": 208\n    },\n    \"add\": {\n      \".npy\": 2208,\n      \".json\": 138,\n      \".yaml\": 69,\n      \".npz\": 69\n    }\n  }\n}"
    }
  ]
}
