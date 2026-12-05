## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T065603Z_062351191fa0_i3543-acceptance",
      "name": "i3543-acceptance",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 97.773,
      "log": "[local path]",
      "log_excerpt": "6.16s call     tests/unit/tennis_scene/pipeline/test_execution_plan.py::test_finalize_clip_exports_the_declared_node[published_scene-2]\n5.94s call     tests/unit/tennis_scene/pipeline/test_execution_plan.py::test_finalize_clip_exports_the_declared_node[scene_assembly-2]\n5.01s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n================= 1141 passed, 8 warnings in 83.36s (0:01:23) ==================\n Container tennis-lab-3543-4ooamxr2-postgres-1 Stopping \n Container tennis-lab-3543-4ooamxr2-postgres-1 Stopped \n Container tennis-lab-3543-4ooamxr2-postgres-1 Removing \n Container tennis-lab-3543-4ooamxr2-postgres-1 Removed \n Volume tennis-lab-3543-4ooamxr2_analytics-postgres-data Removing \n Network tennis-lab-3543-4ooamxr2_default Removing \n Volume tennis-lab-3543-4ooamxr2_analytics-postgres-data Removed \n Network tennis-lab-3543-4ooamxr2_default Removed "
    },
    {
      "job_id": "20261205T065603Z_77b3c6eaf7f5_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 284.657,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 279.73s (0:04:39) ========================\nPre-push pytest exited 0 in 284.48s"
    }
  ]
}
