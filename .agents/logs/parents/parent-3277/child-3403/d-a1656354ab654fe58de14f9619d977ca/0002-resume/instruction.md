## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T094121Z_63255cc07924_i3403-validation-candidate",
      "name": "i3403-validation-candidate",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 298.678,
      "log": "[local path]",
      "log_excerpt": "MATCH video_000/clip_012 df0ef3abdf93140dad64383764623a844f6dcc493b372a5b6b73407f55b8556f\nMATCH video_000/clip_022 e9407aeb10e8443126207c9b72178fa27b35d63046a4c4d9b8bb7510b3d49de1\nMATCH video_000/clip_023 a4ed216b1788f684dae11d6af1a5ad6a43289641a74f8b1f302a9c79082ab063\nMATCH video_000/clip_024 92a0fef3ec3da73f29f102dbcbb42a23897d4fbd291c96b51575153f21075ecf\nMATCH video_000/clip_029 27791839de964cca827062fe382935e87082e5d2c868012bae16c6ec5779a40c\nMATCH video_000/clip_032 ed4d88ac08ba7adacc180f7c33b5f293e9182a789ab5ca7cdf5b895d6d99f8cf\nMATCH video_000/clip_033 d8217c22001f01661834d976fc0544802e131de1c7613717caa50adbedd337ec\nMATCH video_000/clip_045 b9694e70443d7532874450f62d17498ef1f2422bb86eb82f7982b9240d501618\nMATCH video_000/clip_047 f348b817ceee0f24c88c032417e0a632f40aeb75e21aeaac875d256ed49bd0ac\nMATCH video_000/clip_063 e1d4987cf985b8b9c061e36c2fcd0a98632a9d1f4c65c231808d51b443d62415\ncandidate: 11/11 validation NPZ SHA-256 match E015\n337d4f9b1bce8fde0cc89bafd3b47c2ee2b17421 clean"
    },
    {
      "job_id": "20261203T094255Z_5b89cbcafc38_i3403-placement-pytest",
      "name": "i3403-placement-pytest",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 54.104,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n19.95s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_default_pipeline_placement_records_gvhmr_recovery_settings\n5.96s call     tests/integration/tennis_scene/test_fasthmr_recipe.py::test_fast_recipe_publishes_and_reuses_native_lineage\n1.30s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_court_methods_and_paint_measurements_change_cache_identity\n0.95s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_preregistered_test_reference_replay_and_score_use_only_matching_inputs\n0.87s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_equivalent_baseline_allows_an_experimental_candidate\n0.82s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_score_rejects_a_baseline_that_disagrees_with_the_release[mesh-mesh_valid_differences=1]\n0.57s setup    tests/integration/tennis_scene/test_fasthmr_recipe.py::test_fast_recipe_rejects_changed_weights_even_without_requests[publication]\n0.40s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_people_model_selections_bind_their_own_backends[dino-rtmpose-x]\n0.32s setup    tests/integration/tennis_scene/test_fasthmr_recipe.py::test_fast_recipe_rejects_pt32_import_in_pt16_load\n0.30s setup    tests/integration/tennis_scene/test_fasthmr_recipe.py::test_fast_recipe_publishes_and_reuses_native_lineage\n============================= 245 passed in 49.95s ============================="
    },
    {
      "job_id": "20261203T094121Z_94d4a5bad170_i3403-prepush",
      "name": "i3403-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 241.131,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n================== 1 failed, 285 passed in 236.66s (0:03:56) ==================="
    }
  ]
}
