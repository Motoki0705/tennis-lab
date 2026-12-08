## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T183224Z_21053d6f8019_i3806-trajectory-train",
      "name": "i3806-trajectory-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 66.423,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_054 12 None intercepted_before_bounce\nvideo_000/clip_055 8 None tracking_gap\nvideo_000/clip_057 5 None flight_gap_contact_possible\nvideo_000/clip_059 9 1 None\nvideo_000/clip_061 7 None tracking_gap\nvideo_000/clip_060 9 1 None\nvideo_000/clip_062 5 None flight_gap_contact_possible\nvideo_000/clip_058 15 None same_side_or_unresolved_consecutive_contacts\nvideo_000/clip_065 4 None no_live_contact\nvideo_000/clip_067 7 None flight_gap_contact_possible\nvideo_000/clip_066 9 None near_line\nvideo_000/clip_068 8 None same_side_or_unresolved_consecutive_contacts"
    },
    {
      "job_id": "20261207T183225Z_2bb5e12ecca0_i3806-trajectory-postgres",
      "name": "i3806-trajectory-postgres",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 53.214,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE   KeyError: 'features'\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n=================== 1 failed, 7 passed, 1 warning in 48.06s ===================="
    }
  ]
}
