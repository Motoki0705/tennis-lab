## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T204322Z_10622f98543e_i4570-prepush-257a5fbda",
      "name": "i4570-prepush-257a5fbda",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1011.63,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 250.18s (0:04:10) ========================\nPre-push pytest exited 0 in 254.95s"
    },
    {
      "job_id": "20261212T204322Z_145c3304d72c_i4570-regression-257a5fbda",
      "name": "i4570-regression-257a5fbda",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 755.271,
      "log": "[local path]",
      "log_excerpt": "ERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_heatmap_publication_requires_both_files\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_prediction_receipt_gap_reuses_heatmap[False]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_prediction_receipt_gap_reuses_heatmap[True]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_receipt_gap_rejects_changed_heatmap_before_registration[score]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_receipt_gap_rejects_changed_heatmap_before_registration[x]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_receipt_gap_rejects_changed_heatmap_before_registration[missing_reference]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_receipt_gap_rejects_changed_heatmap_before_registration[redirect]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_database_gap_reuses_prediction_receipt[False]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_database_gap_reuses_prediction_receipt[True]\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_concurrent_inference_has_one_model_call_sequence\nERROR tests/unit/tasks/ball_detection/annotation/test_inference.py::test_different_model_unknown_clip_and_tamper_are_not_reinferred\n====== 21 failed, 1187 passed, 2 skipped, 20 errors in 683.23s (0:11:23) ======="
    },
    {
      "job_id": "20261212T204322Z_3cae6b89e90c_i4570-layout-257a5fbda",
      "name": "i4570-layout-257a5fbda",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 781.822,
      "log": "[local path]",
      "log_excerpt": "0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]"
    },
    {
      "job_id": "20261212T204323Z_dcb4421f537d_i4570-counts-257a5fbda",
      "name": "i4570-counts-257a5fbda",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 931.516,
      "log": "[local path]",
      "log_excerpt": "HEAD 257a5fbdae77bd6d299e1e46ed718a2d1791a829\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 49.5\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 266.6\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 505.9\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 318.6"
    }
  ]
}
