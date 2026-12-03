## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T063017Z_66470c8e7795_c18-major-prepush",
      "name": "c18-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 351.486,
      "log": "[local path]",
      "log_excerpt": "854 nodes (803 run, 51 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
