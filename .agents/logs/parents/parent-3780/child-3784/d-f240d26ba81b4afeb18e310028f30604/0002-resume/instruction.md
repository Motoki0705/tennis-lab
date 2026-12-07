## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T203301Z_0b98b078fcfc_scene-store-source-checksums",
      "name": "scene-store-source-checksums",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2322.619,
      "log": "[local path]",
      "log_excerpt": "{\"errors\": 0, \"io_bytes_by_destination_device\": {\"other_device\": 104606347341, \"same_device\": 3080053224}, \"unique_files\": 35791, \"verified\": {\"adopted_export\": 138, \"component_array\": 33932, \"component_descriptor\": 3170, \"match_clip_media\": 276}}"
    },
    {
      "job_id": "20261207T203706Z_a2506916e10c_scene-store-layout-tests",
      "name": "scene-store-layout-tests",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 339.616,
      "log": "[local path]",
      "log_excerpt": "E           ValueError: match_id must have the form match_NNN, got 'dataset'\nsrc/tennis_scene/match_layout.py:24: ValueError\n19.06s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\n16.89s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n16.63s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]\nFAILED tests/integration/tennis_scene/test_shared_clip_execution.py::test_alternative_people_publication_preserves_legacy_scene[single]\nFAILED tests/integration/tennis_scene/test_shared_clip_execution.py::test_alternative_people_publication_preserves_legacy_scene[batch]\nFAILED tests/integration/tennis_scene/test_shared_clip_execution.py::test_recording_preserves_dataset_publication_identity_and_scene_bytes\nFAILED tests/integration/tennis_scene/test_multiview_scene_cli.py::test_report_reads_the_saved_legacy_generation_after_publication\nFAILED tests/integration/tennis_scene/test_pipeline_cache.py::test_current_fp32_cache_is_reused_in_execute_and_load_modes\nERROR tests/integration/tennis_scene/test_identity_linking_batch.py - ImportE...\n============== 5 failed, 215 passed, 1 error in 333.47s (0:05:33) =============="
    }
  ]
}
