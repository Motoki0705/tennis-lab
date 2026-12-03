## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T050545Z_74c0531cb9ee_i3300-normalization-regressions",
      "name": "i3300-normalization-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 600.084,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n10.71s call     tests/integration/tasks/player_detection/test_annotation_publication.py::test_pose_not_applicable_does_not_block_bbox_teachers\n10.45s call     tests/integration/tasks/player_detection/test_annotation_publication.py::test_pose_publication_resumes_without_inference_and_rechecks_receipt[receipt]\n10.04s call     tests/integration/tasks/player_detection/test_annotation_publication.py::test_pose_only_calls_approved_real_boxes_reuses_and_reads_receipt\n10.04s call     tests/integration/tasks/player_detection/test_annotation_publication.py::test_pose_publication_resumes_without_inference_and_rechecks_receipt[rename]\n9.53s call     tests/integration/tennis_scene/test_person_feature_runtime.py::test_partial_detection_cache_keeps_global_model_passes[2]\n8.63s call     tests/integration/tennis_scene/test_person_feature_runtime.py::test_partial_detection_cache_keeps_global_model_passes[1]\n8.60s call     tests/integration/tennis_scene/test_inference_recording.py::test_multi_clip_executor_records_the_selected_clip_and_camera\n8.38s setup    tests/unit/tasks/player_detection/annotation/pose/test_campaign.py::test_real_images_fake_codex_and_publication[fast]\n8.38s call     tests/integration/tennis_scene/test_person_feature_runtime.py::test_split_features_keep_precision_identity_reuse_and_cache[fp16-float16]\n8.38s setup    tests/unit/tasks/player_detection/annotation/pose/test_campaign.py::test_presence_protects_unknowns_excludes_context_and_respects_boundary\n================ 159 passed, 1 deselected in 323.47s (0:05:23) ================="
    },
    {
      "job_id": "20261203T050545Z_a5f257ee1701_i3300-normalization-prepush",
      "name": "i3300-normalization-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 271.471,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 265.90s (0:04:25) ========================\nPre-push pytest exited 0 in 271.28s"
    },
    {
      "job_id": "20261203T050545Z_d96f932f9c2b_i3300-normalization-declarations",
      "name": "i3300-normalization-declarations",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 161.904,
      "log": "[local path]",
      "log_excerpt": "Serialized worker requests for video_000/clip_007\nSerialized worker requests for video_000/clip_022\nSerialized worker requests for video_000/clip_027\nSerialized worker requests for video_000/clip_030\nSerialized worker requests for video_000/clip_035\nSerialized worker requests for video_000/clip_037\nSerialized worker requests for video_000/clip_041\n{'standard': {'count': 98, 'largest': {'key': ('video_000/clip_007', 'court_detection/cam0'), 'type': 'SharedCourtModule', 'request_bytes': 6024904}}, 'multiview': {'count': 14, 'largest': {'key': ('video_000/clip_035', 'scene_assembly'), 'type': 'TrackedScene', 'request_bytes': 23778}}}"
    }
  ]
}
