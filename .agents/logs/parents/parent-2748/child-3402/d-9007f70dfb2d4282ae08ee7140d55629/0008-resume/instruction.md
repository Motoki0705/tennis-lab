## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T114940Z_b25f607c33dd_c22-assess-development",
      "name": "c22-assess-development",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 695.664,
      "log": "[local path]",
      "log_excerpt": "E4-1-s43 assessed on development and both splits, both boundaries\nE4-1-s44 assessed on development and both splits, both boundaries\nE4-2-s42 assessed on development and both splits, both boundaries\nE4-2-s43 assessed on development and both splits, both boundaries\nE4-2-s44 assessed on development and both splits, both boundaries\nE4-3-s42 assessed on development and both splits, both boundaries\nE4-3-s43 assessed on development and both splits, both boundaries\nE4-3-s44 assessed on development and both splits, both boundaries\nE4-5-s42 assessed on development and both splits, both boundaries\nE4-5-s43 assessed on development and both splits, both boundaries\nE4-5-s44 assessed on development and both splits, both boundaries\nC22 assessment complete: 90 conditions, 180 scopes, 540 split summaries"
    }
  ]
}
