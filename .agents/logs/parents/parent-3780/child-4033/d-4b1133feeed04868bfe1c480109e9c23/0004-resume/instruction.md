## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T002958Z_6a64772d617d_issue-4033-match001-parity",
      "name": "issue-4033-match001-parity",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 64.558,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(self.returncode, self.args, self.stdout,\nrent-3780-issue-4033-primary/.venv/bin/python', '-m', 'src.tennis_scene.analytics.match_build', 'run', PosixPath('data/tennis_multiview/matches/match_001'), '--output', PosixPath('[local path]'), '--database', 'keep', '--derive-fact-policy']' returned non-zero exit status 1."
    },
    {
      "job_id": "20261209T002958Z_e5ed3de16f01_issue-4033-managed-synthetic",
      "name": "issue-4033-managed-synthetic",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 60.682,
      "log": "[local path]",
      "log_excerpt": "no-review: exit=1 seconds=60.50\nmatch_build: Expecting value: line 1 column 1 (char 0)"
    },
    {
      "job_id": "20261209T002958Z_814cd810a29d_issue-4033-unit-and-conventions",
      "name": "issue-4033-unit-and-conventions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 346.756,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: forbidden tennis-scene dependencies:\ntests/e2e/development/test_architecture_boundaries.py:2240: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_dependency_boundaries[analytics]\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 3 failed, 269 passed in 279.54s (0:04:39) ==================="
    }
  ]
}
