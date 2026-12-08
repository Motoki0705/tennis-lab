## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T165937Z_f70cd3aa813e_issue-3752-population-record-checks",
      "name": "issue-3752-population-record-checks",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 50.462,
      "log": "[local path]",
      "log_excerpt": "916 nodes (858 run, 58 group) in [local path] — 0 error(s), 0 warning(s)."
    },
    {
      "job_id": "20261207T165937Z_b070d23030d2_issue-3752-population-record-repro",
      "name": "issue-3752-population-record-repro",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 765.605,
      "log": "[local path]",
      "log_excerpt": "sha256=f62dd24659e18bb9883de8840615115d6396ee84048f968a1b2a6b53b557ec21\nannotated_sequence 3304 strict cells match\nannotated_sequence 3304 strict cells match\nsha256=54be972cb58596f3cb601a0d00d324296d685f874438018a432ec46c4415a5c4\nsha256=3bc558414c9846474fc68913de80917ffacf6a6aae782dc2dc9ce0a3fce02566\nsha256=a2ca175f71c108f90e210f7233a1a26f02ca87b6c31a0abea30edca2d5d1f9a9\nsha256=99e4b023e12d117836ca7acb5746099729d3083e7237a95c2c7d06a4db719354\nsha256=f17444730ec2105caa8d9e748c6c7002c0dc62b5c06256a6fd1fa4805ca50dc4\nsha256=d548216bec9931d70794f08624490058df96c9adf82330427c4d1e1e96885aff\nauto 3344 strict cells match\nauto 3344 strict cells match\n10,060 strict cells, three audits, two reservation preflights and practical comparisons match the recorded digests"
    }
  ]
}
