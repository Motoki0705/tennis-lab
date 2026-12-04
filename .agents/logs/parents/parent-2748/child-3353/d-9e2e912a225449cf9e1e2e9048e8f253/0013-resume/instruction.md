## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T061249Z_9b8a59d80593_c18-major-frozen-evaluation",
      "name": "c18-major-frozen-evaluation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 124.841,
      "log": "[local path]",
      "log_excerpt": "Saved outputs/match-sequence/receipts/review/final/observed-unknown-match_default.json\nSaved outputs/match-sequence/receipts/review/final/observed-c2-match_default.json\nSaved outputs/match-sequence/receipts/review/final/oracle_clip-c2-match_default.json\nSaved outputs/match-sequence/receipts/review/final/observed-unknown-gt_id.json\nSaved outputs/match-sequence/receipts/review/final/observed-c2-gt_id.json\nSaved outputs/match-sequence/receipts/review/final/oracle_clip-c2-gt_id.json"
    }
  ]
}
