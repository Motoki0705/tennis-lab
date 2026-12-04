## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T174157Z_b486980d0da7_c23-unedited-control-parity",
      "name": "c23-unedited-control-parity",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 395.146,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 347, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 343, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 283, in compare_controls\n    raise ValueError(f\"C21 fixed statistics sections differ: {mismatch}\")\nValueError: C21 fixed statistics sections differ: ['generation']"
    }
  ]
}
