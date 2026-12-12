## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T114937Z_19ed7f30054c_issue-4440-prepush-final",
      "name": "issue-4440-prepush-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 901.814,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 242.81s (0:04:02) ========================\nPre-push pytest exited 0 in 247.74s"
    },
    {
      "job_id": "20261212T114937Z_961c6415ecea_issue-4440-affected-final",
      "name": "issue-4440-affected-final",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 653.493,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.analyze_dataset_distribution-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.generate_dataset-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.generate_dataset_samples-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[visualize-blcs]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[visualize-plcs]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[predict-blcs]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[predict-plcs]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.preview_augmentation-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.train-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.visualize-defaults]\n===== 29 failed, 2164 passed, 8 skipped, 33 warnings in 606.06s (0:10:06) ======"
    }
  ]
}
