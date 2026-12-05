## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T010047Z_67e4af750be9_e007-evaluate",
      "name": "e007-evaluate",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 438.319,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nOne-point-per-clip paths missing in match_complete/E4-1-s42, match_complete/E4-1-s44, match_complete/E4-2-s42, match_complete/E4-2-s43, match_complete/E4-2-s44, unconstrained/E4-1-s42, unconstrained/E4-1-s44, unconstrained/E4-2-s42, unconstrained/E4-2-s43, unconstrained/E4-2-s44"
    },
    {
      "job_id": "20261205T010047Z_64ab706dcb04_e007-diagnosis",
      "name": "e007-diagnosis",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 79.5,
      "log": "[local path]",
      "log_excerpt": "Measured unconstrained/B-control\nMeasured match_complete/B-control"
    }
  ]
}
