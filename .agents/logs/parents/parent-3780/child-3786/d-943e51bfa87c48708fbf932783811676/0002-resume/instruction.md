## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T081345Z_bd69215f44ec_i3786-prepush",
      "name": "i3786-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 243.371,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 2 failed, 276 passed in 238.64s (0:03:58) ==================="
    },
    {
      "job_id": "20261208T081345Z_c49e806064dd_i3786-final-regressions",
      "name": "i3786-final-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 547.688,
      "log": "[local path]",
      "log_excerpt": "tests/integration/tennis_scene/test_identity_linking_batch.py::test_failed_clip_blocks_video_publication \n[gw0] [ 48%] PASSED tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False] \ntests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[default] \n[gw3] [ 50%] PASSED tests/integration/tennis_scene/test_identity_linking_batch.py::test_failed_clip_blocks_video_publication \n[gw1] [ 52%] PASSED tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True] \n[gw0] [ 53%] PASSED tests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[default] \ntests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[reversed] \n[gw0] [ 55%] PASSED tests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[reversed] \n19.74s call     tests/integration/tennis_scene/test_identity_linking_batch.py::test_row_join_error_preserves_previously_published_video\n19.07s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\n18.79s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n18.66s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]"
    }
  ]
}
