## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T081954Z_d91f8864a2b6_i3300-review-artifact-parity",
      "name": "i3300-review-artifact-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 33.724,
      "log": "[local path]",
      "log_excerpt": "          \"normalized_node_changes\": [],\n          \"normalized_scene_changes\": [],\n          \"source_changed\": false,\n          \"node_count\": 6,\n          \"component_array_count\": 137,\n          \"scene_array_count\": 29\n        }\n      },\n      \"batch_membership\": {}\n    }\n  }\n}"
    },
    {
      "job_id": "20261203T081954Z_71da6a9ee849_i3300-review-main-cache-reuse",
      "name": "i3300-review-main-cache-reuse",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 154.681,
      "log": "[local path]",
      "log_excerpt": "      \"normalized_scene_changes\": [\n        \"normalized_sidecar_sha256\"\n      ],\n      \"source_changed\": false,\n      \"node_count\": 39,\n      \"component_array_count\": 307,\n      \"scene_array_count\": 33\n    }\n  },\n  \"cuda_initialized\": false,\n  \"wall_s\": 144.83579780100263\n}"
    }
  ]
}
