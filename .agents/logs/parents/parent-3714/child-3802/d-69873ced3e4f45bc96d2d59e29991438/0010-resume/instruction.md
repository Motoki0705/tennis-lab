## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T173544Z_263de5031442_issue-3802-b2-integrated-v6",
      "name": "issue-3802-b2-integrated-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 89.692,
      "log": "[local path]",
      "log_excerpt": "reviewed_sequence clips 69 shots 330\nauto clips 69 shots 425\nval complete\nsynthetic complete\nsynthetic complete"
    },
    {
      "job_id": "20261207T173544Z_aae1bef5ab33_issue-3802-b2-integrated-regression",
      "name": "issue-3802-b2-integrated-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 88.81,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE   AssertionError: assert 'rejects projects.json' in 'analytics: Auto ingest rejects match annotation and manual supplement inputs\\n'\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n=================== 1 failed, 880 passed in 84.88s (0:01:24) ==================="
    },
    {
      "job_id": "20261207T173544Z_6e7adad98027_issue-3802-b2-integrated-prepush",
      "name": "issue-3802-b2-integrated-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 243.15,
      "log": "[local path]",
      "log_excerpt": ".....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 238.85s (0:03:58) ========================\nPre-push pytest exited 0 in 242.99s\nreal 243.13\nuser 233.37\nsys 8.30"
    }
  ]
}
