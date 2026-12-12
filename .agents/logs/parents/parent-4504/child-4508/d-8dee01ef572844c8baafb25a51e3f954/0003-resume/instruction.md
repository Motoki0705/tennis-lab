## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T183601Z_e0a1e3d6c9ab_i4508-trace-best",
      "name": "i4508-trace-best",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1081.938,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(retcode, process.args,\nvenv/bin/python', '-m', 'src.tennis_scene.analytics', 'match-build', 'run', 'data/tennis_multiview/matches/match_001', '--mode', 'annotated_sequence', '--output', '[local path]', '--database', 'cleanup', '--best-estimate']' returned non-zero exit status 1."
    },
    {
      "job_id": "20261212T183601Z_a8fc27dd10f3_i4508-trace-strict",
      "name": "i4508-trace-strict",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1076.233,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(retcode, process.args,\nimary/.venv/bin/python', '-m', 'src.tennis_scene.analytics', 'match-build', 'run', 'data/tennis_multiview/matches/match_001', '--mode', 'annotated_sequence', '--output', '[local path]', '--database', 'cleanup', '--strict']' returned non-zero exit status 1."
    },
    {
      "job_id": "20261212T183601Z_53e5413f775a_i4508-trace-prepush",
      "name": "i4508-trace-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 257.364,
      "log": "[local path]",
      "log_excerpt": "\n======================= 275 passed in 251.11s (0:04:11) ========================\nPre-push pytest exited 0 in 255.64s"
    },
    {
      "job_id": "20261212T183601Z_38630c243e64_i4508-trace-regression",
      "name": "i4508-trace-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1328.808,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\n============================= 925 passed in 52.04s =============================\n================== 32 passed, 3 warnings in 118.54s (0:01:58) =================="
    }
  ]
}
