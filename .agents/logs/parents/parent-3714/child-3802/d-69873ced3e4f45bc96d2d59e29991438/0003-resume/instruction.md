## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T162847Z_9e76f4127358_issue-3802-record-repro",
      "name": "issue-3802-record-repro",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 26.915,
      "log": "[local path]",
      "log_excerpt": "Implementation ea2cbd9c2d0968d4224e3e2b7e4672ee7a1c919d\nRecord 4a62f73ae4528587224a647fa2d4aeac8e0a99c0\nreviewed_sequence clips 69 shots 330\nauto clips 69 shots 425\nreport.json: OK\nline-references.csv: OK\nauto-line-references.csv: OK\nreviewed_sequence-changes.csv: OK\nauto-changes.csv: OK"
    }
  ]
}
