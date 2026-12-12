## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T140132Z_d67ea7b77828_i3476-tensorrt-published-assets",
      "name": "i3476-tensorrt-published-assets",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 171.497,
      "log": "[local path]",
      "log_excerpt": "  OmegaConf.register_new_resolver(\"tennis_dataset\", dataset_output_path)\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-install/repo/src/utils/configuration/output_layout.py:49: UserWarning: register_new_resolver() is deprecated and will be removed in a future release.\nUse register_resolver() instead.\nSee https://github.com/hydra-ecosystem/omegaconf/issues/426 for migration instructions.\n\n  OmegaConf.register_new_resolver(\"tennis_run_id\", new_run_id, use_cache=True)\nWarning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.\nVerified [local path] [local path] [local path] [local path] [local path]"
    },
    {
      "job_id": "20261212T140132Z_d24b687ecc06_i3476-tensorrt-implementation-prepush-db",
      "name": "i3476-tensorrt-implementation-prepush-db",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 389.921,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 370 passed in 382.69s (0:06:22) ========================\nPre-push pytest exited 0 in 389.36s"
    },
    {
      "job_id": "20261212T140132Z_0cfdbb347416_i3476-tensorrt-regressions-final",
      "name": "i3476-tensorrt-regressions-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 295.203,
      "log": "[local path]",
      "log_excerpt": "25.00s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[False]\n19.89s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[True]\n14.33s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\n12.04s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]"
    }
  ]
}
