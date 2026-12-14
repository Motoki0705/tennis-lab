## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T193645Z_70286fe71b31_4511-main-00f77c889",
      "name": "4511-main-00f77c889",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1068.488,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(self.returncode, self.args, self.stdout,\n-528c72ef5/.venv/bin/python', '-m', 'src.tennis_scene.analytics', 'match-build', 'run', 'data/tennis_multiview/matches/match_001', '--mode', 'annotated_sequence', '--output', '[local path]', '--database', 'keep', '--strict']' returned non-zero exit status 1."
    },
    {
      "job_id": "20261212T193645Z_09d493ddceba_4511-best-55d3b4f19",
      "name": "4511-best-55d3b4f19",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1067.862,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(self.returncode, self.args, self.stdout,\nary/.venv/bin/python', '-m', 'src.tennis_scene.analytics', 'match-build', 'run', 'data/tennis_multiview/matches/match_001', '--mode', 'annotated_sequence', '--output', '[local path]', '--database', 'keep', '--best-estimate']' returned non-zero exit status 1."
    },
    {
      "job_id": "20261212T193645Z_b5108923780b_4511-tests-55d3b4f19",
      "name": "4511-tests-55d3b4f19",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1325.928,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nunit.log started\nunit.log 0 69.01 s\npostgres.log started\npostgres.log 0 146.34 s\nRemoved dedicated test DB"
    },
    {
      "job_id": "20261212T193646Z_38227a58e894_4511-prepush-55d3b4f19",
      "name": "4511-prepush-55d3b4f19",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1203.878,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 260.93s (0:04:20) ========================\nPre-push pytest exited 0 in 265.60s\n\nreal\t4m25.917s\nuser\t3m46.869s\nsys\t0m9.873s"
    }
  ]
}
