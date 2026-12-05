## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T145605Z_c9e2d0043049_i3490-c23-final-rss",
      "name": "i3490-c23-final-rss",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1156.758,
      "log": "[local path]",
      "log_excerpt": "        \"RssAnon\": 896952,\n        \"RssFile\": 268064,\n        \"VmRSS\": 1165016\n      },\n      \"case\": \"E4-5-s43-repeat-10\",\n      \"difference_percent\": 1.770901152770863,\n      \"fd\": 835,\n      \"npy_maps\": 828,\n      \"trimmed\": true\n    }\n  ]\n}"
    },
    {
      "job_id": "20261204T145605Z_cc1adcab7788_i3490-c23-final-parity",
      "name": "i3490-c23-final-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 617.528,
      "log": "[local path]",
      "log_excerpt": "          \"dde90bea10ac82850255010da1f83c547d1d00e6bf15d759c23006dc2345ed21\"\n        ],\n        \"statistics_with_baseline_generation_sha256\": [\n          \"225714dc23a77dd0a6d57c2275b0fbb8f7655f784e5416cddd66f990dbfe2840\",\n          \"225714dc23a77dd0a6d57c2275b0fbb8f7655f784e5416cddd66f990dbfe2840\"\n        ]\n      }\n    }\n  },\n  \"completed_after_only\": \"E4-5-s44\",\n  \"passed\": true\n}"
    },
    {
      "job_id": "20261204T145605Z_33984ac69e8c_i3490-final-prepush",
      "name": "i3490-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 347.403,
      "log": "[local path]",
      "log_excerpt": "run knowledge-reproduction ('knowledge/runs/run-i3449-sequence-error-propagation/replay_conditions.py' matches 'knowledge/runs/**')"
    }
  ]
}
