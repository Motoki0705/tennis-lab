## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261214T164110Z_18110b7bb187_grpo-4451-final-drive-sha256",
      "name": "grpo-4451-final-drive-sha256",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 747.211,
      "log": "[local path]",
      "log_excerpt": "Drive SHA-256 verified for 16 final checkpoint and merged-model files."
    },
    {
      "job_id": "20261214T164729Z_40c974077f0e_grpo-4451-final-prepush-09cfd3d91",
      "name": "grpo-4451-final-prepush-09cfd3d91",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 272.941,
      "log": "[local path]",
      "log_excerpt": "979 nodes (916 run, 63 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
