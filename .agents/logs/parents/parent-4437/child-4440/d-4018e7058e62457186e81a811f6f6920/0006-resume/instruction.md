## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T124116Z_17072a9cf3f7_issue-4440-prepush-ci-fixes",
      "name": "issue-4440-prepush-ci-fixes",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 389.178,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 380.45s (0:06:20) ========================\nPre-push pytest exited 0 in 388.70s"
    },
    {
      "job_id": "20261212T124116Z_f7c0a338d96e_issue-4440-compare-ci-baseline",
      "name": "issue-4440-compare-ci-baseline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 592.888,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/integration/tennis_scene/test_recipe_graphs.py::test_standard_family_graph[standard_player_only]\nFAILED tests/integration/tennis_scene/test_recipe_graphs.py::test_standard_family_graph[monocular_plcs_single_view]\nFAILED tests/integration/tennis_scene/test_recipe_graphs.py::test_standard_family_graph[ecpose]\nFAILED tests/integration/tennis_scene/test_recipe_graphs.py::test_standard_family_graph[monocular_plcs_multi_view]\nFAILED tests/unit/tennis_scene/test_person_model_assets.py::test_pipeline_and_visualization_share_body_model_and_smpl_regressor\nFAILED tests/integration/tennis_scene/test_ecpose_recipe.py::test_dataset_publication_binds_ecpose_to_the_scene_backend_and_release\nFAILED tests/integration/tennis_scene/test_video_court_side.py::test_shared_marker_requires_an_admitted_clip_and_its_published_component\nFAILED tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\nFAILED tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]\nFAILED tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_current_component_has_real_rgb_pts_and_separate_gsi\n================== 19 failed, 33 warnings, 1 error in 43.17s ==================="
    },
    {
      "job_id": "20261212T124429Z_9376c88500e8_issue-4440-main-ci-48975704692",
      "name": "issue-4440-main-ci-48975704692",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1625.436,
      "log": "[local path]",
      "log_excerpt": "PU tests (2)\"},{\"conclusion\":\"failure\",\"databaseId\":150637015083,\"name\":\"CPU tests (9)\"},{\"conclusion\":\"failure\",\"databaseId\":150637015085,\"name\":\"CPU tests (3)\"},{\"conclusion\":\"failure\",\"databaseId\":150637015276,\"name\":\"CPU tests (5)\"},{\"conclusion\":\"failure\",\"databaseId\":150643521476,\"name\":\"Python\"}],\"status\":\"completed\",\"url\":\"https://github.com/Motoki0705/tennis-lab/actions/runs/48975704692\"}"
    }
  ]
}
