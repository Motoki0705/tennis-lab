## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T114703Z_d7f8d7796c7a_i3303-fixed-seven",
      "name": "i3303-fixed-seven",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 4826.536,
      "log": "[local path]",
      "log_excerpt": "7.45s call     tests/integration/tennis_scene/test_cpu_workers.py::test_worker_clip_error_preserves_diagnostics_and_isolates_only_when_requested[True]\n6.95s call     tests/integration/tennis_scene/test_player_triangulation_workers.py::test_failed_solve_reaps_triangulation_processes[interrupt]\n5.87s call     tests/integration/tennis_scene/test_cpu_workers.py::test_fatal_worker_failure_withdraws_private_files[exit-process .* terminated abruptly]\n4.60s call     tests/integration/tennis_scene/test_cpu_workers.py::test_fatal_worker_failure_withdraws_private_files[unexpected-Unexpected CPU failure]\n=================================== FAILURES ===================================\nE       AssertionError: unexpected tennis-scene re-exports:\ntests/e2e/development/test_architecture_boundaries.py:2131: AssertionError\nE       AssertionError: forbidden tennis-scene dependencies:\ntests/e2e/development/test_architecture_boundaries.py:2201: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_does_not_reexport_imported_symbols\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_dependency_boundaries[runtime]\n================== 2 failed, 284 passed in 242.17s (0:04:02) ==================="
    }
  ]
}
