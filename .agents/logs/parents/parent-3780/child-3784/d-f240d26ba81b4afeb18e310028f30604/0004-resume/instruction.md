## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T220106Z_23c86f6fdea3_scene-store-match-verification",
      "name": "scene-store-match-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1617.729,
      "log": "[local path]",
      "log_excerpt": "{\"clips\": 69, \"files\": 31162, \"manifest_sha256\": \"c3ee49b4fcc22caae339472cd7a9e4501a28c8de9e61eee981890a3e6a3d3f2a\", \"match_id\": \"match_001\"}\n{\"clips\": 69, \"files\": 31162, \"manifest_sha256\": \"c3ee49b4fcc22caae339472cd7a9e4501a28c8de9e61eee981890a3e6a3d3f2a\", \"match_id\": \"match_001\"}\n_kp_3d_vis.npy\": 69, \"player_observed.npy\": 69, \"player_position.npy\": 69, \"player_rejection_code.npy\": 69, \"player_smpl_valid.npy\": 69, \"player_track_ids.npy\": 69, \"player_valid.npy\": 69, \"player_yaw.npy\": 69, \"smpl_betas.npy\": 69, \"smpl_body_pose.npy\": 69, \"smpl_global_orient.npy\": 69, \"smpl_vertices_local.npy\": 69, \"width.npy\": 69}, \"non_identity_arrays\": 2484, \"portable_scene_documents\": 3062}"
    },
    {
      "job_id": "20261207T220218Z_bdcd2b3c1d4a_scene-store-web-control-no-policy",
      "name": "scene-store-web-control-no-policy",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 837.533,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261207T221200Z_dd1d54560837_scene-store-affected-pipeline",
      "name": "scene-store-affected-pipeline",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 385.489,
      "log": "[local path]",
      "log_excerpt": "E           ValueError: Multiview scene belongs to a different source\nsrc/tennis_scene/multiview_scene/publication.py:165: ValueError\n            raise OSError(\"simulated stop before the first rename\")\n            with pytest.raises(OSError, match=\"simulated stop before\"):\n            raise ValueError(\"Dataset publication requires a completed multiview scene\")\n>           raise ValueError(\"Multiview scene belongs to a different source\")\nE           ValueError: Multiview scene belongs to a different source\nsrc/tennis_scene/multiview_scene/publication.py:165: ValueError\nFAILED tests/integration/tennis_scene/test_shared_clip_execution.py::test_alternative_people_publication_requires_overwrite_of_the_match_scene[single]\nFAILED tests/integration/tennis_scene/test_multiview_scene_cli.py::test_report_reads_the_saved_legacy_generation_after_publication\nFAILED tests/integration/tennis_scene/test_multiview_scene_cli.py::test_restore_uses_pending_receipt_before_the_first_pointer_change\n================== 3 failed, 127 passed in 380.18s (0:06:20) ==================="
    },
    {
      "job_id": "20261207T223033Z_77acd1f8ceb4_scene-store-match-ingest-db",
      "name": "scene-store-match-ingest-db",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 35.831,
      "log": "[local path]",
      "log_excerpt": "[local path]"
    }
  ]
}
