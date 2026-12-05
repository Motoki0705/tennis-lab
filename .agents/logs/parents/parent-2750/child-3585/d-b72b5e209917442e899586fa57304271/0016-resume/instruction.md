## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T164122Z_e7a2a1770df6_i3585-m2-a1-resume-smoke",
      "name": "i3585-m2-a1-resume-smoke",
      "state": "failed",
      "exit_code": 3,
      "duration_seconds": 98.625,
      "log": "[local path]",
      "log_excerpt": "jq: error: syntax error, unexpected end, expecting IDENT or __loc__ (Unix shell quoting issues?) at <top-level>, line 1:\njq: 1 compile error\nsubmission_failed mode=resume rows=5 exit_code=3"
    }
  ]
}
