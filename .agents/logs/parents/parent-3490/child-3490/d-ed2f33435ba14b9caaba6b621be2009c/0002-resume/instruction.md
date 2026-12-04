## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T092722Z_95554c06ca44_i3490-c23-parity-after",
      "name": "i3490-c23-parity-after",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 469.322,
      "log": "[local path]",
      "log_excerpt": "          \"b1679920298949f316dac044d03de85c5db7f9468bab6a3bae4c2dbc0d5a3c2d\"\n        ],\n        \"statistics_with_baseline_generation_sha256\": [\n          \"225714dc23a77dd0a6d57c2275b0fbb8f7655f784e5416cddd66f990dbfe2840\",\n          \"225714dc23a77dd0a6d57c2275b0fbb8f7655f784e5416cddd66f990dbfe2840\"\n        ]\n      }\n    }\n  },\n  \"completed_after_only\": \"E4-5-s44\",\n  \"passed\": true\n}"
    },
    {
      "job_id": "20261204T092722Z_582f46925ae8_i3490-c23-rss-ten",
      "name": "i3490-c23-rss-ten",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 915.625,
      "log": "[local path]",
      "log_excerpt": "      \"npy_maps\": 828,\n      \"vmrss_kib\": 1081264\n    },\n    {\n      \"case\": \"E4-5-s43-repeat-10\",\n      \"difference_percent\": 12.252685132843414,\n      \"fd\": 835,\n      \"npy_maps\": 828,\n      \"vmrss_kib\": 1080248\n    }\n  ]\n}"
    },
    {
      "job_id": "20261204T093010Z_5d47acb57a62_i3490-prepush",
      "name": "i3490-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 268.346,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 261.90s (0:04:21) ========================\nPre-push pytest exited 0 in 268.08s"
    }
  ]
}
