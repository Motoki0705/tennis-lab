## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T000847Z_97f6876ca1cf_e001-baseline",
      "name": "e001-baseline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 801.876,
      "log": "[local path]",
      "log_excerpt": "Pinned baseline train metrics and input pins match the historical run"
    },
    {
      "job_id": "20261205T001745Z_245ce0b1fe38_e001-control",
      "name": "e001-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 48.509,
      "log": "[local path]",
      "log_excerpt": "Measured unconstrained/B-control\nMeasured match_complete/B-control"
    },
    {
      "job_id": "20261205T001745Z_df80b10fe84b_e001-degradation",
      "name": "e001-degradation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 392.382,
      "log": "[local path]",
      "log_excerpt": "Measured unconstrained/E4-1-s42\nMeasured match_complete/E4-1-s42\nMeasured unconstrained/E4-1-s43\nMeasured match_complete/E4-1-s43\nMeasured unconstrained/E4-1-s44\nMeasured match_complete/E4-1-s44\nMeasured unconstrained/E4-2-s42\nMeasured match_complete/E4-2-s42\nMeasured unconstrained/E4-2-s43\nMeasured match_complete/E4-2-s43\nMeasured unconstrained/E4-2-s44\nMeasured match_complete/E4-2-s44"
    }
  ]
}
