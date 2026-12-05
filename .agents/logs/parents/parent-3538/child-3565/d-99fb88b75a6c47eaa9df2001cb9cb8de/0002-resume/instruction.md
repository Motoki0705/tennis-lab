## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T080352Z_ab676ac2cb39_tennis-web-v6-build",
      "name": "tennis-web-v6-build",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 298.958,
      "log": "[local path]",
      "log_excerpt": " Container tennis-web-dev-postgres-1 Starting \n Container tennis-web-dev-postgres-1 Started \n Container tennis-web-dev-postgres-1 Waiting \n Container tennis-web-dev-postgres-1 Healthy \n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n{\n  \"clip_count\": 69,\n  \"mode\": \"annotated_sequence\",\n  \"statistics_version\": \"analytics_statistics.v12\",\n  \"snapshot_count\": 1646\n}"
    },
    {
      "job_id": "20261205T082405Z_713b3bbeee69_tennis-web-prepush",
      "name": "tennis-web-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 261.231,
      "log": "[local path]",
      "log_excerpt": "        assert job[\"strategy\"][\"fail-fast\"] is False\nE       AssertionError: assert ['postgres', ...is_web/tests'] == ['-m', 'postg...ne/analytics']\ntests/e2e/development/test_ci_test_lanes.py:394: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent\nFAILED tests/e2e/development/test_ci_test_lanes.py::test_actions_parallelize_lint_and_cpu_shards_and_always_aggregate\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 4 failed, 436 passed in 256.24s (0:04:16) ==================="
    }
  ]
}
