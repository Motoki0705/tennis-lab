## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T061228Z_bdd714348d61_pr3219-selfcheck-clean-checkout",
      "name": "pr3219-selfcheck-clean-checkout",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 585.613,
      "log": "[local path]",
      "log_excerpt": "0.21s call     tests/unit/tasks/court_detection/visualization/presentation/test_hybrid_fit_search.py::test_config_render_modes_and_no_unknown_keys\n0.21s call     tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[court_detection.scripts.train-defaults]\n0.19s call     tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[ball_detection.training.convnext_heatmap.cli-defaults]\n0.18s call     tests/unit/tasks/base/test_checkpoint_inputs.py::test_task_hydra_training_boundaries_accept_explicit_artifact_inputs[resume-ball_detection]\n0.17s call     tests/unit/tasks/ball_detection/test_configuration_semantics.py::test_training_defaults_to_v2_store[train]\n0.17s call     tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[ball_detection.evaluation.heatmap_cli-defaults]\n0.15s call     tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[ball_refiner_3d.scripts.train-defaults]\n0.15s call     tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[ball_detection.scripts.visualize-defaults]\n0.15s call     tests/unit/tasks/base/test_checkpoint_inputs.py::test_task_hydra_training_boundaries_accept_explicit_artifact_inputs[init_weights-ball_detection]\n================== 76 passed, 52 warnings in 91.64s (0:01:31) ==================\nisolated pytest elapsed=103.65 exit=0\nisolated checkout tested staged diff bae781b925e3004e684b20e30fb7751f6db41b4754ee80e2f6eceaaf7432ac57, pytest exit=0"
    }
  ]
}
