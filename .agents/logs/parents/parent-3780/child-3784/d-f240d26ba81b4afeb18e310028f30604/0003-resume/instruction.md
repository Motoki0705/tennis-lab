## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T212646Z_cc55ed09ab34_scene-store-migrate-match",
      "name": "scene-store-migrate-match",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2004.825,
      "log": "[local path]",
      "log_excerpt": "Verified match_001/clip_058\nVerified match_001/clip_059\nVerified match_001/clip_060\nVerified match_001/clip_061\nVerified match_001/clip_062\nVerified match_001/clip_063\nVerified match_001/clip_064\nVerified match_001/clip_065\nVerified match_001/clip_066\nVerified match_001/clip_067\nVerified match_001/clip_068\n{\"clips\": 69, \"copies\": {\"copied\": 14360, \"deduplicated\": 13173}, \"applied\": true}"
    },
    {
      "job_id": "20261207T213059Z_7bb4783e99b0_scene-store-layout-regressions",
      "name": "scene-store-layout-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 177.052,
      "log": "[local path]",
      "log_excerpt": "s, v, ids),[local path]    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^[local path]  File \"./src/tennis_scene/pipeline/components/people/player_identity_features.py\", line 168, in join_detection_rows\\n    raise ValueError(f\"{name}: selected tracks have no source detection rows\")[local path] cam0: selected tracks have no source detection rows\\n'\ntests/integration/tennis_scene/test_identity_linking_batch.py:273: AssertionError\n>           raise ValueError(\"Clip store source/schema mismatch; use a separate clip store\")\nE           ValueError: Clip store source/schema mismatch; use a separate clip store\nsrc/tennis_scene/pipeline/storage/clip_store.py:243: ValueError\n>           raise ValueError(\"Clip store source/schema mismatch; use a separate clip store\")\nE           ValueError: Clip store source/schema mismatch; use a separate clip store\nsrc/tennis_scene/pipeline/storage/clip_store.py:243: ValueError\nFAILED tests/integration/tennis_scene/test_identity_linking_batch.py::test_legacy_v3_event_annotation_is_rejected_before_execution\nFAILED tests/integration/tennis_scene/test_pipeline_cache.py::test_pre_runtime_cache_requires_schema_regeneration[player_selection/cam0-2-3]\nFAILED tests/integration/tennis_scene/test_pipeline_cache.py::test_pre_runtime_cache_requires_schema_regeneration[person_tracking/cam0-5-7]\n=================== 3 failed, 92 passed in 173.72s (0:02:53) ==================="
    },
    {
      "job_id": "20261207T214434Z_226771bdcaad_scene-store-web-control",
      "name": "scene-store-web-control",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 719.3,
      "log": "[local path]",
      "log_excerpt": "Evidence directory build.A2GMi6y3\nBuild exited 1. See build.stderr in the private evidence directory."
    },
    {
      "job_id": "20261207T215401Z_47b7adc2642c_scene-store-shared-layout-tests",
      "name": "scene-store-shared-layout-tests",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 111.889,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\n        with pytest.raises(ValueError, match=\"evidence disagrees\"):\n>           raise ValueError(f\"{clip_id}: scene media must be match-relative\")\nE           ValueError: match_001/clip_000: scene media must be match-relative\nsrc/tennis_scene/pipeline/storage/scene_source.py:49: ValueError\n            with pytest.raises(ValueError, match=\"court_side.*override\"):\n>           raise ValueError(f\"{clip_id}: scene media must be match-relative\")\nE           ValueError: match_001/clip_000: scene media must be match-relative\nsrc/tennis_scene/pipeline/storage/scene_source.py:49: ValueError\nFAILED tests/integration/tennis_scene/test_video_court_side.py::test_shared_player_build_load_and_publish_without_ball\nFAILED tests/integration/tennis_scene/test_video_court_side.py::test_shared_marker_requires_an_admitted_clip_and_its_published_component\n=================== 2 failed, 41 passed in 108.64s (0:01:48) ==================="
    }
  ]
}
