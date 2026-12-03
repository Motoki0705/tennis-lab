## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T103608Z_c82b99772628_i3403-review-candidate",
      "name": "i3403-review-candidate",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 302.123,
      "log": "[local path]",
      "log_excerpt": "{\"clip_id\": \"video_000/clip_002\", \"held_root_rows\": 4, \"held_mesh_rows\": 4, \"refit_intervals\": [{\"player_id\": 1, \"start\": 395, \"end\": 407}], \"refit_rows\": 12, \"max_matrix_abs_error\": 8.179657502715987e-08, \"max_rotation_delta_rad\": 8.225124738268956e-08}\n{\"clip_id\": \"video_000/clip_012\", \"held_root_rows\": 6, \"held_mesh_rows\": 6, \"refit_intervals\": [{\"player_id\": 1, \"start\": 219, \"end\": 236}, {\"player_id\": 1, \"start\": 323, \"end\": 342}], \"refit_rows\": 36, \"max_matrix_abs_error\": 1.0873644573465568e-07, \"max_rotation_delta_rad\": 1.097456791476259e-07}\n{\"clip_id\": \"video_000/clip_022\", \"held_root_rows\": 0, \"held_mesh_rows\": 0, \"refit_intervals\": [{\"player_id\": 2, \"start\": 0, \"end\": 1}], \"refit_rows\": 1, \"max_matrix_abs_error\": 3.2615426498461275e-08, \"max_rotation_delta_rad\": 3.3141750294927634e-08}\n{\"clip_id\": \"video_000/clip_023\", \"held_root_rows\": 5, \"held_mesh_rows\": 5, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_024\", \"held_root_rows\": 0, \"held_mesh_rows\": 0, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_029\", \"held_root_rows\": 0, \"held_mesh_rows\": 0, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_032\", \"held_root_rows\": 0, \"held_mesh_rows\": 0, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_033\", \"held_root_rows\": 0, \"held_mesh_rows\": 0, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_045\", \"held_root_rows\": 3, \"held_mesh_rows\": 3, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_047\", \"held_root_rows\": 4, \"held_mesh_rows\": 4, \"refit_intervals\": [], \"refit_rows\": 0, \"max_matrix_abs_error\": 0.0, \"max_rotation_delta_rad\": 0.0}\n{\"clip_id\": \"video_000/clip_063\", \"held_root_rows\": 0, \"held_mesh_rows\": 0, \"refit_intervals\": [{\"player_id\": 3, \"start\": 305, \"end\": 321}], \"refit_rows\": 16, \"max_matrix_abs_error\": 8.446400034944901e-08, \"max_rotation_delta_rad\": 9.87322233556087e-08}\nStageRecorder.finish passed on all validation clips. {\"clips\": 11, \"held_root_rows\": 22, \"held_mesh_rows\": 22, \"refit_intervals\": 5, \"refit_rows\": 65, \"max_matrix_abs_error\": 1.0873644573465568e-07, \"max_rotation_delta_rad\": 1.097456791476259e-07}"
    },
    {
      "job_id": "20261203T103608Z_cee4c19c8389_i3403-review-baseline",
      "name": "i3403-review-baseline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 301.856,
      "log": "[local path]",
      "log_excerpt": "MATCH video_000/clip_012 cddc702549469a41677773dd5ab1b4376fc6ee14363d23ec5fa1f523f032b1e7\nMATCH video_000/clip_022 1f26ef146f9a06de71b3b658561a457e2ce84c8e05f479efe80248ef464d631a\nMATCH video_000/clip_023 9c89137088eb6911ee67f22249d09fa9e51d15cadabc6897927a3cbb2916515f\nMATCH video_000/clip_024 aa7ea570607f74e870943152526ab0993efe57bdce8b0c3cff5e267b8267fd3e\nMATCH video_000/clip_029 27791839de964cca827062fe382935e87082e5d2c868012bae16c6ec5779a40c\nMATCH video_000/clip_032 baaf4688cc992a5afd20f5bb26ad0e75fa1816a49f1e47d3d2603725735a2ea1\nMATCH video_000/clip_033 3a4fb2b1dcb59b838a20b0912d8ce1f8616236ea5a7bdc8eb95d3bc114d1936d\nMATCH video_000/clip_045 3cb79faf858c67946394fd47aaee1d1949063490353d8d2658b31c2b944d5d89\nMATCH video_000/clip_047 db9358a414af3a464b5d66aa4ef6bd818b2a4312bf0874172853e05318a84da6\nMATCH video_000/clip_063 8fc68819d63f324200c0f126815b148ada0f9bbd129f580e924ae020b6297a8e\nbaseline: 11/11 validation NPZ SHA-256 match E015\n321db02e98d5172138336025d45085c388446a6a clean"
    },
    {
      "job_id": "20261203T103608Z_cd58ffac50e3_i3403-review-pytest",
      "name": "i3403-review-pytest",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 241.089,
      "log": "[local path]",
      "log_excerpt": "4.69s call     tests/integration/tennis_scene/test_ecpose_recipe.py::test_dataset_publication_binds_ecpose_to_the_scene_backend_and_release\n1.57s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_court_methods_and_paint_measurements_change_cache_identity\n0.89s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_preregistered_test_reference_replay_and_score_use_only_matching_inputs\n0.87s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_score_rejects_a_baseline_that_disagrees_with_the_release[mesh-mesh_valid_differences=1]\n0.81s call     tests/unit/tennis_scene/visualization/blender/export/test_export_placement.py::test_export_uses_the_selected_plate_camera\n0.81s call     tests/integration/tennis_scene/test_ecpose_recipe.py::test_one_joint_pass_supplies_both_compatible_feature_artifacts\n0.79s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_equivalent_baseline_allows_an_experimental_candidate\n0.78s call     tests/unit/tennis_scene/visualization/blender/export/test_export_placement.py::test_saved_refit_mesh_feeds_placement_export_and_ranking[rank]\n0.73s setup    tests/integration/tennis_scene/test_fasthmr_recipe.py::test_fast_recipe_rejects_changed_weights_even_without_requests[plan]\n0.71s call     tests/unit/tennis_scene/visualization/blender/export/test_export_placement.py::test_export_rejects_invalid_t0\n0.71s call     tests/unit/tennis_scene/visualization/blender/export/test_export_placement.py::test_export_rejects_plate_video_hash_mismatch\n============================= 315 passed in 54.19s ============================="
    },
    {
      "job_id": "20261203T103608Z_cdae4e2a7500_i3403-review-prepush",
      "name": "i3403-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 261.423,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 256.24s (0:04:16) ========================\nPre-push pytest exited 0 in 261.24s"
    }
  ]
}
