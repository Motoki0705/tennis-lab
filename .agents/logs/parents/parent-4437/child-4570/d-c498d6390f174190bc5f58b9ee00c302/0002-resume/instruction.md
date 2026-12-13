## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T200658Z_b8984abf8095_i4570-counts-353cd4b46",
      "name": "i4570-counts-353cd4b46",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 311.602,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 26624 reserved + 4096 requested > 26741 limit)\nHEAD 353cd4b464cd81534925b40533810eb0a3dcfb25\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 0.8\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 8.5\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 23.1\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 44.1"
    },
    {
      "job_id": "20261212T200658Z_f4a7d60bae76_i4570-regression-353cd4b46",
      "name": "i4570-regression-353cd4b46",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1173.449,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.generate_dataset-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.generate_dataset_samples-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.preview_augmentation-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.train-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.visualize-defaults]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[visualize-blcs]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[visualize-plcs]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[predict-blcs]\nFAILED tests/unit/utils/test_output_layout.py::test_visualize_mode_shares_log_identity_with_artifact[predict-plcs]\nERROR tests/unit/utils/configuration/test_discovery.py - ImportError while im...\n======= 30 failed, 1165 passed, 2 skipped, 1 error in 502.04s (0:08:22) ========"
    },
    {
      "job_id": "20261212T200659Z_6709659d371e_i4570-prepush-353cd4b46",
      "name": "i4570-prepush-353cd4b46",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 562.932,
      "log": "[local path]",
      "log_excerpt": "________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\nImportError while importing test module './tests/unit/utils/configuration/test_audit.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\nImportError while importing test module './tests/unit/utils/configuration/test_contracts.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\nERROR tests/unit/utils/configuration/test_audit.py\nERROR tests/unit/utils/configuration/test_contracts.py\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 35.24s =============================="
    }
  ]
}
