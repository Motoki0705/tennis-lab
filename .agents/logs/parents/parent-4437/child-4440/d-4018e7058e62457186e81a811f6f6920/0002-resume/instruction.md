## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T100927Z_b2cc1bceabad_issue-4440-prepush-verified",
      "name": "issue-4440-prepush-verified",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 377.523,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 370.35s (0:06:10) ========================\nPre-push pytest exited 0 in 377.26s"
    },
    {
      "job_id": "20261212T100927Z_199ca9abe68c_issue-4440-pytest-full",
      "name": "issue-4440-pytest-full",
      "state": "cancelled",
      "exit_code": 143,
      "duration_seconds": 5750.977,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 50%]\n........................................................................ [ 51%]\n........................................................................ [ 51%]\n.....................................................................F.. [ 51%]\n..................................................F..................... [ 51%]\n........................................................................ [ 52%]\n...........................................FFFF......................... [ 52%]\n..........................................F............................. [ 52%]\n.......s................................................................ [ 53%]\n........................................................................ [ 53%]\n............................F........................................... [ 53%]\n.....E....E..E..E.................E.E..E...........FFFFFFFFFFF..EE.E"
    },
    {
      "job_id": "20261212T100944Z_e7c086edbc61_issue-4440-cpu-and-regression",
      "name": "issue-4440-cpu-and-regression",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 865.273,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/unit/tasks/ball_detection/test_configuration_semantics.py::test_training_defaults_to_v2_store[train]\nFAILED tests/unit/tasks/ball_detection/test_configuration_semantics.py::test_training_defaults_to_v2_store[train_meiji_mixed]\nFAILED tests/unit/tasks/ball_detection/test_configuration_semantics.py::test_training_does_not_default_missing_candidate_settings\nFAILED tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_learning_results[learning0]\nFAILED tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_learning_results[learning1]\nFAILED tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_learning_results[learning2]\nFAILED tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_learning_results[learning3]\nFAILED tests/e2e/tasks/annotation/test_workflow.py::test_scene_entrypoint_annotates_continues_reloads_triangulates_and_publishes\nERROR tests/unit/tasks/ball_detection/models/mdd/test_config.py::test_temporal_configs_keep_widths_and_require_explicit_saved_fields\n!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 9 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!\n!!!!!!!!!!!! xdist.dsession.Interrupted: stopping after 6 failures !!!!!!!!!!!!!\n= 8 failed, 1741 passed, 8 skipped, 21 warnings, 1 error in 811.68s (0:13:31) =="
    }
  ]
}
