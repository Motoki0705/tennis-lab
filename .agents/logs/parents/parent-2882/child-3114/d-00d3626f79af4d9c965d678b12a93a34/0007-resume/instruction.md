## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T163738Z_db71b434f6df_meiji-v6-identity-round2-replay",
      "name": "meiji-v6-identity-round2-replay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 332.831,
      "log": "[local path]",
      "log_excerpt": "comparison/identity_comparison.json: OK\n\": \"1639815bb31db108124709d72c95b63080a6952094b22b6749b0a975b2625543\", \"longest_unknown_observed_interval\": 6, \"observed_frames\": 184562, \"tracking_sha256\": \"3571918d7ed13ddc18dc45c61b371ca35bd46219863d866eaed63a5a16e99a4b\", \"tracks_with_unknown_observations\": 4, \"unknown_observed_frames\": 13, \"unknown_observed_frames_by_reason\": {\"visual_review_inconclusive\": 13}, \"unknown_observed_intervals\": 5}\n{\"gallery_sha256\": \"bbc08f0966a45cdf5b9f74b79c318a1042493439c717e59c175da6df82e6306e\", \"links_sha256\": \"f916744adbe938b281aa71c12ca49742331215fd202e3098a22eef65e8cbce37\", \"registry_sha256\": \"7778e72263d5c2d400de14b7083a6cbb44a32a9fadcf71bd7e99c6e574c86264\", \"tracking_sha256\": \"3571918d7ed13ddc18dc45c61b371ca35bd46219863d866eaed63a5a16e99a4b\"}\new_identity\": 0, \"unresolved\": 0}, \"unresolved\": {\"accepted\": 3, \"mixed_track\": 0, \"new_identity\": 0, \"unresolved\": 0}}, \"gt_status\": {\"accepted\": 271, \"mixed_track\": 2, \"new_identity\": 0, \"unresolved\": 3}, \"pair_f1\": 1.0, \"pair_fn\": 0, \"pair_fp\": 0, \"pair_precision\": 1.0, \"pair_recall\": 1.0, \"pair_tp\": 9047}, \"comparison_sha256\": \"9fb6dfb7d865a3673bc8db7b3cd0fae2fe7b578f72b6928aa2614f81ee9b5d68\"}\nByte-identical 1639815bb31db108124709d72c95b63080a6952094b22b6749b0a975b2625543 annotation/gt_cross_clip.json\nByte-identical 1f243e4a2a7c5d5115b98aac3800cb74e5721c0eb2e27385352e9a085fa1513e annotation/gt_tracking_audit.json\nByte-identical 009da84a81243b0f78e4e612ff67916fa50267fd36fffcb967879f9b656b6bc4 auto/auto_link_inputs.json\nByte-identical 7778e72263d5c2d400de14b7083a6cbb44a32a9fadcf71bd7e99c6e574c86264 auto/identity_registry.json\nByte-identical f916744adbe938b281aa71c12ca49742331215fd202e3098a22eef65e8cbce37 auto/player_identity_links.json\nByte-identical bbc08f0966a45cdf5b9f74b79c318a1042493439c717e59c175da6df82e6306e auto/identity_gallery.json\nByte-identical 9fb6dfb7d865a3673bc8db7b3cd0fae2fe7b578f72b6928aa2614f81ee9b5d68 comparison/identity_comparison.json\nAll seven documents match 9fdd704073ed77e16eef06d51798a95a716e0efb on 3c6bbca336480cf4ba9ef0429491c14519c5630f"
    },
    {
      "job_id": "20261201T163738Z_355f8535fc7d_meiji-v6-identity-round2-prepush",
      "name": "meiji-v6-identity-round2-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 294.056,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: unresolved repository imports:\ntests/e2e/development/test_architecture_boundaries.py:2543: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_static_src_import_modules_exist\n================== 1 failed, 280 passed in 287.72s (0:04:47) ==================="
    }
  ]
}
