## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T075136Z_3111508c8b9d_i2775-round1-pytest",
      "name": "i2775-round1-pytest",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 562.579,
      "log": "[local path]",
      "log_excerpt": "9.89s call     tests/integration/tennis_scene/test_identity_linking_batch.py::test_failed_clip_blocks_video_publication\n6.76s call     tests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error\n1.13s setup    tests/integration/tennis_scene/test_identity_linking_batch.py::test_failed_clip_blocks_video_publication\n1.07s setup    tests/integration/tennis_scene/test_identity_linking_batch.py::test_row_join_error_preserves_previously_published_video\nFAILED tests/integration/tennis_scene/test_video_batch.py::test_single_entry_concurrent_export_cannot_mix_batch_publication[single]\nFAILED tests/integration/tennis_scene/test_fp32_cache_compatibility.py::test_exact_multiview_pose_patch_preserves_the_standard_recipe_identity\nFAILED tests/integration/tennis_scene/test_fp32_cache_compatibility.py::test_live_tracking_reassignment_preserves_standard_recipe_code_sha256[torch]\nFAILED tests/integration/tennis_scene/test_fp32_cache_compatibility.py::test_live_tracking_reassignment_preserves_standard_recipe_code_sha256[tensorrt]\nFAILED tests/integration/tennis_scene/test_fp32_cache_compatibility.py::test_multiview_integration_preserves_main_source_identity\nERROR tests/integration/tennis_scene/test_fp32_cache_compatibility.py::test_exact_pose_comparison_patch_preserves_the_standard_recipe_identity\nERROR tests/integration/tennis_scene/test_fp32_cache_compatibility.py::test_exact_multiview_tracking_patch_preserves_the_standard_recipe_identity\n============= 5 failed, 357 passed, 2 errors in 551.02s (0:09:11) =============="
    },
    {
      "job_id": "20261129T075244Z_af2cc0132710_i2775-round1-cache-proof",
      "name": "i2775-round1-cache-proof",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 31.595,
      "log": "[local path]",
      "log_excerpt": "      \"solver_cpu_ms\": 16.423,\n      \"pure_nodes\": 135,\n      \"pair_f1\": 0.854701,\n      \"fmr\": 0.0,\n      \"tp\": 1650,\n      \"fp\": 0,\n      \"fn\": 561,\n      \"gallery_updates\": 0,\n      \"wrong_updates\": 0\n    }\n  }\n}"
    },
    {
      "job_id": "20261129T075244Z_cb07cd97cb07_i2775-round1-knowledge-check",
      "name": "i2775-round1-knowledge-check",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 56.464,
      "log": "[local path]",
      "log_excerpt": "ERROR: 000112-run-meiji-body-placement-diagnosis.md: duplicate task sequence ('tennis_scene', 112)\n799 nodes (748 run, 51 group) in [local path] — 1 error(s), 0 warning(s)."
    }
  ]
}
