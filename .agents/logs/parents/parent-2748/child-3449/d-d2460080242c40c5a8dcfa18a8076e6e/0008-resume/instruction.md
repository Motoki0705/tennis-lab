## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T180721Z_b63d32f06fd5_c23-c15-database-parity-retry",
      "name": "c23-c15-database-parity-retry",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 134.678,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/resume_c15.py\", line 454, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/resume_c15.py\", line 450, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/resume_c15.py\", line 387, in resume\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 140, in control_statistics\nKeyError: 'source_event_ids'"
    }
  ]
}
