## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T180235Z_ceee91b2dbed_c23-c15-database-parity",
      "name": "c23-c15-database-parity",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 8.449,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/resume_c15.py\", line 451, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/resume_c15.py\", line 447, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/resume_c15.py\", line 326, in resume\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/execution.py\", line 54, in fixed_bytes\n    raise ValueError(f\"SHA-256 differs from the registered input: {path}\")\nValueError: SHA-256 differs from the registered input: ./outputs/c23/control-parity/parity.json"
    }
  ]
}
