## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T185119Z_9bdd26f90e0d_i3806-trajectory-train-revision",
      "name": "i3806-trajectory-train-revision",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 82.232,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_057 6 None near_line\nvideo_000/clip_055 9 None tracking_gap\nvideo_000/clip_059 9 1 None\nvideo_000/clip_060 9 1 None\nvideo_000/clip_061 7 None tracking_gap\nvideo_000/clip_062 8 1 None\nvideo_000/clip_065 4 None no_live_contact\nvideo_000/clip_058 15 None same_side_or_unresolved_consecutive_contacts\nvideo_000/clip_054 9 None service_fault_followed_by_return\nvideo_000/clip_066 9 None near_line\nvideo_000/clip_067 8 None point_truncated\nvideo_000/clip_068 8 None flight_gap_contact_possible"
    },
    {
      "job_id": "20261207T185122Z_003c532070c2_i3806-trajectory-postgres-revision",
      "name": "i3806-trajectory-postgres-revision",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 56.544,
      "log": "[local path]",
      "log_excerpt": "============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 8 items\n\ntests/integration/tennis_scene/analytics/test_auto_postgres.py ........  [100%]\n\n======================== 8 passed, 1 warning in 51.00s ========================="
    }
  ]
}
