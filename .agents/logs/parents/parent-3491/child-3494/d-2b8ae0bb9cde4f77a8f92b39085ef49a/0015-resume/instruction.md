## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T002830Z_08376b9afb99_issue3494-review-compatibility",
      "name": "issue3494-review-compatibility",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 122.583,
      "log": "[local path]",
      "log_excerpt": "  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 566, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 550, in main\nModuleNotFoundError: No module named 'src'\nTraceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 566, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 562, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 385, in compare_controls\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 61, in frozen_baseline\n    raise CalledProcessError(retcode, process.args,\nrktrees/parent-3491-issue-3494-primary/.venv/bin/python', '-B', './knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py', 'c15-snapshot', './data/tennis_multiview/processed/meiji_4cam']' returned non-zero exit status 1.\n  \"status\": \"failed\",\ntrees/parent-3491-issue-3494-primary/.venv/bin/python', '-B', './knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py', 'c15-snapshot', './data/tennis_multiview/processed/meiji_4cam']' returned non-zero exit status 1.\","
    },
    {
      "job_id": "20261205T002830Z_f8a353976a01_issue3494-review-baseline",
      "name": "issue3494-review-baseline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1457.505,
      "log": "[local path]",
      "log_excerpt": "  },\n  \"modes\": {\n    \"match_complete\": {\n      \"peak_rss_kib\": 1039184,\n      \"wall_seconds\": 32.51650768000036\n    },\n    \"unconstrained\": {\n      \"peak_rss_kib\": 1039504,\n      \"wall_seconds\": 33.18097418600155\n    }\n  }\n}"
    }
  ]
}
