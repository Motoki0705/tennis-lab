## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261210T025759Z_f6817206aea0_issue-4180-windows-e2e",
      "name": "issue-4180-windows-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 384.209,
      "log": "[local path]",
      "log_excerpt": ", \"snapshot_count\": 3240, \"label_source_kinds\": {\"human_reviewed\": 3}, \"terminal_causes\": {\"net_error\": 1, \"out_long\": 1, \"unreturned\": 1}, \"review_sha256\": \"05a36c957d4f504b2e917631e335e1448d41d192daec5b4beabb402ca47088af\", \"statistics_sha256\": \"89e506c865499fc0676fe85459303775c1202d61cc85fa57f018882f91a9845a\", \"manifest_sha256\": \"40b7c5c525150afdcd4a97f2c9cc321839c306b0d91065d66975ce113f6c21b9\"}"
    }
  ]
}
