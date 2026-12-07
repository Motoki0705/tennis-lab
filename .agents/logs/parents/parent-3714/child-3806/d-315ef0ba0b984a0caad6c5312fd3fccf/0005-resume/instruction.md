## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T185615Z_693afc898e8c_i3806-trajectory-development",
      "name": "i3806-trajectory-development",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 95.209,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_055 9 None tracking_gap\nvideo_000/clip_059 9 1 None\nvideo_000/clip_060 9 1 None\nvideo_000/clip_061 7 None tracking_gap\nvideo_000/clip_062 8 1 None\nvideo_000/clip_054 9 None service_fault_followed_by_return\nvideo_000/clip_065 4 None no_live_contact\nvideo_000/clip_058 15 None same_side_or_unresolved_consecutive_contacts\nvideo_000/clip_063 6 None intercepted_before_bounce\nvideo_000/clip_067 8 None point_truncated\nvideo_000/clip_066 9 None near_line\nvideo_000/clip_068 8 None flight_gap_contact_possible"
    }
  ]
}
