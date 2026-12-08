## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T053602Z_282d6075d320_issue3927-scoring-labels",
      "name": "issue3927-scoring-labels",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1884.011,
      "log": "[local path]",
      "log_excerpt": "    \"checksums_sha256\": \"8f0b56697256bc0b7eb3d1cda4c99a64c1848e92cb37d64572d140248641d100\",\n    \"existing_evaluation_sha256\": {\n      \"evaluation/player_identity.json\": \"5822094dac5cc283c782c8722eacc5609a5d13235237ad730710115f5649b25c\",\n      \"evaluation/splits.json\": \"7a31ae7875b3dad7c309ba7cf6e790e78f59838a5631e4b39a365ecf69102133\",\n      \"evaluation/visual_hitters.json\": \"bb33bd897189411cdb5ec6a219d95133a2ef99f1cd905ce55bcff8b9de06fcaf\"\n    },\n    \"file_count\": 36605,\n    \"match_manifest_sha256\": \"da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d\",\n    \"preserved_annotation_files\": 142,\n    \"previous_checksums_sha256\": \"ddd00dbbee2e75d523a9ac14191031133680d6fb9b146f6c8146f33ac0a9c9fe\"\n  }\n}"
    }
  ]
}
