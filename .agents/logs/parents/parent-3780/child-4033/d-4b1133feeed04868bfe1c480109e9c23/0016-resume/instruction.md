## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T233011Z_268c049e7e32_issue-4033-direct-match-evidence",
      "name": "issue-4033-direct-match-evidence",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 422.756,
      "log": "[local path]",
      "log_excerpt": "verify-manifest exit=0 seconds=247\ncompare-annotations exit=0 seconds=38\nannotated-statistics exit=0 seconds=63\nprepare-human-review exit=0 seconds=75\nGenerated review, manifest and checksum bytes match their initial digests."
    }
  ]
}
