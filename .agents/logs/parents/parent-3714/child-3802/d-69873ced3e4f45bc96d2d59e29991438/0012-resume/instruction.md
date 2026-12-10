## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T175234Z_2941006e0e11_issue-3802-b2-record-final",
      "name": "issue-3802-b2-record-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 76.57,
      "log": "[local path]",
      "log_excerpt": "v6/line-references.csv: OK\nv6/auto-line-references.csv: OK\nv6/reviewed_sequence-changes.csv: OK\nv6/auto-changes.csv: OK\nval.json: OK\nval-audit.csv: OK\nsynthetic complete\nsynthetic complete\nsynthetic-3802/synthetic.json: OK\nsynthetic-3802/synthetic-line-calls.csv: OK\nsynthetic-62587/synthetic.json: OK\nsynthetic-62587/synthetic-line-calls.csv: OK"
    }
  ]
}
